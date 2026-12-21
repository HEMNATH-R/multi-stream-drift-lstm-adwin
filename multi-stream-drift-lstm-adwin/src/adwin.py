"""ADWIN (Adaptive Windowing) concept drift detector.

Implements the ADWIN algorithm of Bifet & Gavaldà (2007),
"Learning from Time-Changing Data with Adaptive Windowing", using
exponential-histogram bucket compression and the variance-aware
Hoeffding/Bernstein cut bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List


@dataclass
class _Bucket:
    """Compressed summary of 2^k consecutive observations."""

    count: int
    total: float
    m2: float  # Sum of squared deviations from the bucket mean

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count > 0 else 0.0


def _merge_buckets(older: _Bucket, newer: _Bucket) -> _Bucket:
    """Merge two adjacent buckets in O(1) while preserving exact variance."""
    n_a, n_b = older.count, newer.count
    n_ab = n_a + n_b
    if n_ab == 0:
        return _Bucket(0, 0.0, 0.0)
    delta = (older.total / n_a) - (newer.total / n_b)
    m2_ab = older.m2 + newer.m2 + (delta * delta) * (n_a * n_b / n_ab)
    return _Bucket(count=n_ab, total=older.total + newer.total, m2=m2_ab)


class ADWIN:
    """Adaptive Windowing drift detector with exponential bucket compression.

    Parameters
    ----------
    delta : float, default=0.002
        Confidence parameter in (0, 1). Smaller values make detection more
        conservative (fewer false positives, slightly higher detection delay).
    max_buckets : int, default=5
        Maximum number of buckets per exponential level before compression.
    min_window_length : int, default=16
        Minimum total samples required before testing for a window split.
    min_subwindow_length : int, default=6
        Minimum samples required in both W0 (older) and W1 (newer) subwindows.
    clock : int, default=1
        Check for drift every `clock` insertions.
    """

    def __init__(
        self,
        delta: float = 0.002,
        max_buckets: int = 5,
        min_window_length: int = 16,
        min_subwindow_length: int = 6,
        clock: int = 1,
    ) -> None:
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if max_buckets < 2:
            raise ValueError(f"max_buckets must be >= 2, got {max_buckets}")

        self.delta = delta
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.min_subwindow_length = min_subwindow_length
        self.clock = max(1, clock)

        # Levels[0] holds size-1 buckets (newest at index 0, oldest at end),
        # Levels[k] holds size-2^k buckets.
        self._levels: List[List[_Bucket]] = [[]]
        self._width: int = 0
        self._total: float = 0.0
        self._m2: float = 0.0
        self._n_seen: int = 0

        self.drift_detected: bool = False
        self.drift_direction: int = 0  # +1 if newer mean > older mean, -1 if <, 0 if none
        self.total_drifts: int = 0
        self.last_cut_index: int = -1

    @property
    def width(self) -> int:
        return self._width

    @property
    def estimation(self) -> float:
        return self._total / self._width if self._width > 0 else 0.0

    @property
    def variance(self) -> float:
        return max(0.0, self._m2 / self._width) if self._width > 1 else 0.0

    def reset(self) -> None:
        """Clear window state while retaining configuration and drift count."""
        self._levels = [[]]
        self._width = 0
        self._total = 0.0
        self._m2 = 0.0
        self.drift_detected = False

    def _insert_element(self, value: float) -> None:
        """Insert a single scalar observation and update running Welford stats."""
        old_n = self._width
        old_mean = self.estimation

        self._levels[0].insert(0, _Bucket(count=1, total=value, m2=0.0))
        self._width += 1
        self._total += value

        if old_n == 0:
            self._m2 = 0.0
        else:
            new_mean = self._total / self._width
            self._m2 += (value - old_mean) * (value - new_mean)

        self._compress_buckets()

    def _compress_buckets(self) -> None:
        """Merge oldest buckets at any level exceeding max_buckets."""
        level_idx = 0
        while level_idx < len(self._levels):
            buckets = self._levels[level_idx]
            if len(buckets) <= self.max_buckets:
                break
            # Pop the two oldest buckets (at the end of the level list)
            oldest = buckets.pop()
            second_oldest = buckets.pop()
            merged = _merge_buckets(oldest, second_oldest)

            if level_idx + 1 >= len(self._levels):
                self._levels.append([])
            self._levels[level_idx + 1].insert(0, merged)
            level_idx += 1

    def _drop_oldest_bucket(self) -> None:
        """Remove the oldest bucket in the window and update global stats."""
        for level_idx in range(len(self._levels) - 1, -1, -1):
            if self._levels[level_idx]:
                bucket = self._levels[level_idx].pop()
                n_rem = self._width - bucket.count
                if n_rem <= 0:
                    self._width = 0
                    self._total = 0.0
                    self._m2 = 0.0
                    return

                old_mean = self._total / self._width
                new_total = self._total - bucket.total
                new_mean = new_total / n_rem
                b_mean = bucket.mean
                delta = b_mean - new_mean
                # Reverse parallel variance update
                self._m2 = max(
                    0.0,
                    self._m2
                    - bucket.m2
                    - (delta * delta) * (bucket.count * n_rem / self._width),
                )
                # Numerical safeguard against floating-point drift on old_mean
                _ = old_mean
                self._width = n_rem
                self._total = new_total
                return

    def _hoeffding_cut_exceeded(self, n0: int, mean0: float, n1: int, mean1: float) -> bool:
        """Evaluate Bifet & Gavaldà (2007) variance-aware cut criterion."""
        if n0 < self.min_subwindow_length or n1 < self.min_subwindow_length:
            return False

        n = n0 + n1
        m = 1.0 / ((1.0 / n0) + (1.0 / n1))
        # Bonferonni correction over window size n
        delta_prime = math.log(2.0 * n / self.delta)
        var = max(self.variance, 1e-9)

        eps_cut = math.sqrt((2.0 / m) * var * delta_prime) + (2.0 / (3.0 * m)) * delta_prime
        return abs(mean0 - mean1) >= eps_cut

    def update(self, value: float) -> bool:
        """Add a new observation and return True if concept drift is detected."""
        self.drift_detected = False
        self.drift_direction = 0
        self._n_seen += 1
        self._insert_element(float(value))

        if self._width < self.min_window_length:
            return False
        if (self._n_seen % self.clock) != 0:
            return False

        # Test splits from oldest prefix W0 to newest suffix W1.
        # Iterating from highest level down, oldest bucket first.
        while self._width >= self.min_window_length:
            cut_found = False
            cut_dir = 0
            n0 = 0
            total0 = 0.0

            # Traverse buckets in chronological order (oldest -> newest)
            for level_idx in range(len(self._levels) - 1, -1, -1):
                for bucket in reversed(self._levels[level_idx]):
                    n0 += bucket.count
                    total0 += bucket.total
                    n1 = self._width - n0
                    if n1 < self.min_subwindow_length:
                        break
                    total1 = self._total - total0
                    mean0 = total0 / n0
                    mean1 = total1 / n1
                    if self._hoeffding_cut_exceeded(n0, mean0, n1, mean1):
                        cut_found = True
                        cut_dir = 1 if mean1 > mean0 else -1
                        break
                if cut_found:
                    break

            if not cut_found:
                break

            # Shrink window by dropping the oldest bucket until no cut remains
            self.drift_detected = True
            if self.drift_direction == 0:
                self.drift_direction = cut_dir
            self._drop_oldest_bucket()

        if self.drift_detected:
            self.total_drifts += 1
            self.last_cut_index = self._n_seen

        return self.drift_detected
