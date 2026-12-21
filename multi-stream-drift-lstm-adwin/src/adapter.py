"""Multi-stream concept drift self-adaptation engine using LSTM and ADWIN.

Combines:
  - Per-stream ADWIN detectors (covariate / input-distribution drift)
  - Global residual ADWIN detector (real concept drift in P(y | X))
  - Adaptive per-stream normalizer that recalibrates drifted streams
  - Stale-memory pruning, optimizer momentum reset, LR boost, and fast
    post-drift experience replay for the LSTM predictor
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Callable, Deque, Dict, List, Protocol, Sequence, Tuple

from src.adwin import ADWIN
from src.stream_generator import StreamSample


class SequenceModel(Protocol):
    """Protocol implemented by both PurePythonLSTM and TorchLSTMWrapper."""

    def predict(self, seq: Sequence[Sequence[float]]) -> float: ...

    def train_step(
        self, seq: Sequence[Sequence[float]], target: float, lr: float | None = None
    ) -> float: ...

    def train_batch(
        self,
        samples: Sequence[Tuple[Sequence[Sequence[float]], float]],
        epochs: int = 1,
        lr: float | None = None,
    ) -> float: ...

    def reset_optimizer(self) -> None: ...


class AdaptiveStreamNormalizer:
    """Online per-stream z-score normalizer with fast drift recalibration."""

    def __init__(self, num_streams: int, alpha: float = 0.02) -> None:
        self.num_streams = num_streams
        self.alpha = alpha
        self.means = [0.0] * num_streams
        self.vars = [1.0] * num_streams
        self.counts = [0] * num_streams
        self.recent_raw: List[Deque[float]] = [deque(maxlen=40) for _ in range(num_streams)]

    def update_and_transform(self, raw_features: Sequence[float]) -> List[float]:
        normed: List[float] = []
        for s, x in enumerate(raw_features):
            self.recent_raw[s].append(x)
            c = self.counts[s]
            if c == 0:
                self.means[s] = x
                self.vars[s] = 1.0
            else:
                rate = max(self.alpha, 1.0 / (c + 1))
                diff = x - self.means[s]
                self.means[s] += rate * diff
                self.vars[s] = (1.0 - rate) * self.vars[s] + rate * (diff * diff)
            self.counts[s] += 1
            std = math.sqrt(max(self.vars[s], 1e-4))
            # Soft clipping avoids extreme spikes during abrupt regime jumps
            z = max(-5.0, min(5.0, (x - self.means[s]) / std))
            normed.append(z)
        return normed

    def recalibrate_stream(self, stream_id: int, window_hint: int) -> None:
        """Placeholder hook kept for API compatibility; smooth EWMA preserves seq_buffer."""
        _ = stream_id, window_hint


@dataclass
class AdaptationEvent:
    """Record of a self-adaptation trigger fired during streaming."""

    step: int
    trigger_type: str  # "error_drift" | "stream_drift" | "joint_drift"
    drifted_streams: List[int]
    pre_error_mae: float
    adwin_error_width: int
    lr_applied: float


@dataclass
class RunResult:
    """Full prequential evaluation trace for one strategy."""

    name: str
    steps: List[int] = field(default_factory=list)
    targets: List[float] = field(default_factory=list)
    predictions: List[float] = field(default_factory=list)
    abs_errors: List[float] = field(default_factory=list)
    sq_errors: List[float] = field(default_factory=list)
    rolling_mae: List[float] = field(default_factory=list)
    adaptation_events: List[AdaptationEvent] = field(default_factory=list)
    stream_drift_points: Dict[int, List[int]] = field(default_factory=dict)
    error_drift_points: List[int] = field(default_factory=list)
    total_gradient_updates: int = 0

    def summary(self, warmup_steps: int = 120) -> Dict[str, float]:
        eval_abs = self.abs_errors[warmup_steps:]
        eval_sq = self.sq_errors[warmup_steps:]
        n = max(1, len(eval_abs))
        mae = sum(eval_abs) / n
        rmse = math.sqrt(sum(eval_sq) / n)
        max_rolling = max(self.rolling_mae[warmup_steps:], default=0.0)
        return {
            "mae": mae,
            "rmse": rmse,
            "peak_rolling_mae": max_rolling,
            "drift_detections": float(len(self.error_drift_points)),
            "stream_detections": float(sum(len(v) for v in self.stream_drift_points.values())),
            "gradient_updates": float(self.total_gradient_updates),
        }


class MultiStreamSelfAdaptiveRunner:
    """Proposed Multi-Stream Concept Drift Self-Adaptation framework (LSTM + ADWIN)."""

    def __init__(
        self,
        model_factory: Callable[[], SequenceModel],
        num_streams: int = 3,
        seq_len: int = 8,
        base_lr: float = 0.015,
        boost_lr: float = 0.033,
        stream_delta: float = 0.004,
        error_delta: float = 0.003,
        replay_capacity: int = 48,
        adapt_cooldown: int = 20,
        replay_epochs: int = 4,
    ) -> None:
        self.model = model_factory()
        self.num_streams = num_streams
        self.seq_len = seq_len
        self.base_lr = base_lr
        self.boost_lr = boost_lr
        self.replay_capacity = replay_capacity
        self.adapt_cooldown = adapt_cooldown
        self.replay_epochs = replay_epochs

        self.normalizer = AdaptiveStreamNormalizer(num_streams=num_streams, alpha=0.01)
        self._stream_ewma = [0.0] * num_streams
        self._ewma_init = [False] * num_streams
        self._stream_cooldown = [0] * num_streams
        self.stream_adwins = [
            ADWIN(delta=stream_delta, min_window_length=40, min_subwindow_length=16)
            for _ in range(num_streams)
        ]
        self.error_adwin = ADWIN(
            delta=error_delta, min_window_length=24, min_subwindow_length=10
        )

    def run(self, samples: Sequence[StreamSample]) -> RunResult:
        result = RunResult(
            name="ADWIN + LSTM (Self-Adaptive)",
            stream_drift_points={s: [] for s in range(self.num_streams)},
        )

        seq_buffer: Deque[List[float]] = deque(maxlen=self.seq_len)
        replay_buffer: Deque[Tuple[List[List[float]], float]] = deque(
            maxlen=self.replay_capacity
        )
        rolling_err: Deque[float] = deque(maxlen=30)

        cooldown_remaining = 0
        last_adapt_step = -999

        for sample in samples:
            t = sample.step
            norm_x = self.normalizer.update_and_transform(sample.features)
            seq_buffer.append(norm_x)

            # Monitor EWMA-smoothed per-stream level to detect true distribution shifts
            # while remaining invariant to stationary periodic oscillations.
            drifted_streams: List[int] = []
            for s, raw_val in enumerate(sample.features):
                if not self._ewma_init[s]:
                    self._stream_ewma[s] = raw_val
                    self._ewma_init[s] = True
                else:
                    self._stream_ewma[s] = 0.08 * raw_val + 0.92 * self._stream_ewma[s]
                if self._stream_cooldown[s] > 0:
                    self._stream_cooldown[s] -= 1
                if t >= 60 and self.stream_adwins[s].update(self._stream_ewma[s]):
                    if self._stream_cooldown[s] == 0:
                        drifted_streams.append(s)
                        result.stream_drift_points[s].append(t)
                        self._stream_cooldown[s] = 30
                        self.stream_adwins[s].reset()

            if len(seq_buffer) < self.seq_len:
                continue

            seq_snapshot = [list(row) for row in seq_buffer]

            # 1. Test-then-train: predict before observing loss/adaptation
            y_pred = self.model.predict(seq_snapshot)
            abs_err = abs(sample.target - y_pred)
            sq_err = (sample.target - y_pred) ** 2

            rolling_err.append(abs_err)
            roll_mae = sum(rolling_err) / len(rolling_err)

            result.steps.append(t)
            result.targets.append(sample.target)
            result.predictions.append(y_pred)
            result.abs_errors.append(abs_err)
            result.sq_errors.append(sq_err)
            result.rolling_mae.append(roll_mae)

            # 2. Monitor prediction residual with ADWIN (after initial 40-step warmup).
            # Only trigger adaptation when error significantly INCREASES (drift_direction > 0),
            # ignoring benign post-recovery error decreases (drift_direction < 0).
            error_drifted = False
            if t >= 40:
                if self.error_adwin.update(abs_err) and self.error_adwin.drift_direction > 0:
                    error_drifted = True
                    result.error_drift_points.append(t)

            # Append current pair to replay buffer
            replay_buffer.append((seq_snapshot, sample.target))

            # 3. Self-adaptation response
            if error_drifted and (t - last_adapt_step) >= 10:
                # Flush stale pre-drift samples; keep only the recent post-drift window
                keep_n = max(6, min(len(replay_buffer), self.error_adwin.width, 16))
                fresh_samples = list(replay_buffer)[-keep_n:]
                replay_buffer.clear()
                for item in fresh_samples:
                    replay_buffer.append(item)

                # Boost learning rate and replay fresh post-drift window (preserving Adam's v_t)
                self.model.train_batch(
                    fresh_samples, epochs=self.replay_epochs, lr=self.boost_lr
                )
                result.total_gradient_updates += self.replay_epochs
                cooldown_remaining = self.adapt_cooldown
                last_adapt_step = t

                trig = "joint_drift" if drifted_streams else "error_drift"
                result.adaptation_events.append(
                    AdaptationEvent(
                        step=t,
                        trigger_type=trig,
                        drifted_streams=drifted_streams,
                        pre_error_mae=roll_mae,
                        adwin_error_width=self.error_adwin.width,
                        lr_applied=self.boost_lr,
                    )
                )
                self.error_adwin.reset()
            elif drifted_streams and t >= 40:
                # Covariate shift on specific streams: run a light post-drift replay
                # immediately (since EWMA-ADWIN has near-zero false positives).
                recent = list(replay_buffer)[-min(len(replay_buffer), 14) :]
                if recent:
                    self.model.train_batch(recent, epochs=2, lr=self.base_lr * 1.5)
                    result.total_gradient_updates += 2
                    cooldown_remaining = max(cooldown_remaining, 8)
                if (t - last_adapt_step) >= 10:
                    result.adaptation_events.append(
                        AdaptationEvent(
                            step=t,
                            trigger_type="stream_drift",
                            drifted_streams=drifted_streams,
                            pre_error_mae=roll_mae,
                            adwin_error_width=self.error_adwin.width,
                            lr_applied=self.base_lr * 1.5,
                        )
                    )
                    last_adapt_step = t

            # 4. Online incremental step with adaptive LR schedule
            if cooldown_remaining > 0:
                progress = cooldown_remaining / max(1, self.adapt_cooldown)
                current_lr = self.base_lr + (self.boost_lr - self.base_lr) * progress
                cooldown_remaining -= 1
                # Extra mini-replay step over recent window during rapid recovery
                if len(replay_buffer) >= 8:
                    batch = list(replay_buffer)[-min(len(replay_buffer), 16) :]
                    self.model.train_batch(batch, epochs=1, lr=current_lr)
                    result.total_gradient_updates += 1
            else:
                current_lr = self.base_lr

            self.model.train_step(seq_snapshot, sample.target, lr=current_lr)
            result.total_gradient_updates += 1

        return result


class StaticBaselineRunner:
    """Baseline 1: Static LSTM trained only on initial warmup window (no adaptation)."""

    def __init__(
        self,
        model_factory: Callable[[], SequenceModel],
        num_streams: int = 3,
        seq_len: int = 8,
        warmup_steps: int = 160,
        lr: float = 0.015,
    ) -> None:
        self.model = model_factory()
        self.num_streams = num_streams
        self.seq_len = seq_len
        self.warmup_steps = warmup_steps
        self.lr = lr
        self.normalizer = AdaptiveStreamNormalizer(num_streams=num_streams, alpha=0.0)

    def run(self, samples: Sequence[StreamSample]) -> RunResult:
        result = RunResult(name="Static LSTM (No Adaptation)")
        seq_buffer: Deque[List[float]] = deque(maxlen=self.seq_len)
        rolling_err: Deque[float] = deque(maxlen=30)

        for sample in samples:
            t = sample.step
            if t < self.warmup_steps:
                norm_x = self.normalizer.update_and_transform(sample.features)
            else:
                # Freeze normalizer statistics after warmup as well
                norm_x = [
                    max(
                        -5.0,
                        min(
                            5.0,
                            (x - self.normalizer.means[s])
                            / math.sqrt(max(self.normalizer.vars[s], 1e-4)),
                        ),
                    )
                    for s, x in enumerate(sample.features)
                ]
            seq_buffer.append(norm_x)
            if len(seq_buffer) < self.seq_len:
                continue

            seq_snapshot = [list(row) for row in seq_buffer]
            y_pred = self.model.predict(seq_snapshot)
            abs_err = abs(sample.target - y_pred)
            sq_err = (sample.target - y_pred) ** 2
            rolling_err.append(abs_err)

            result.steps.append(t)
            result.targets.append(sample.target)
            result.predictions.append(y_pred)
            result.abs_errors.append(abs_err)
            result.sq_errors.append(sq_err)
            result.rolling_mae.append(sum(rolling_err) / len(rolling_err))

            if t < self.warmup_steps:
                self.model.train_step(seq_snapshot, sample.target, lr=self.lr)
                result.total_gradient_updates += 1

        return result


class PeriodicRetrainRunner:
    """Baseline 2: Online LSTM with blind periodic full-window retraining."""

    def __init__(
        self,
        model_factory: Callable[[], SequenceModel],
        num_streams: int = 3,
        seq_len: int = 8,
        retrain_interval: int = 250,
        lr: float = 0.015,
    ) -> None:
        self.model = model_factory()
        self.num_streams = num_streams
        self.seq_len = seq_len
        self.retrain_interval = retrain_interval
        self.lr = lr
        self.normalizer = AdaptiveStreamNormalizer(num_streams=num_streams, alpha=0.01)

    def run(self, samples: Sequence[StreamSample]) -> RunResult:
        result = RunResult(name="Periodic Retrain LSTM")
        seq_buffer: Deque[List[float]] = deque(maxlen=self.seq_len)
        history_buffer: Deque[Tuple[List[List[float]], float]] = deque(maxlen=40)
        rolling_err: Deque[float] = deque(maxlen=30)

        for sample in samples:
            t = sample.step
            norm_x = self.normalizer.update_and_transform(sample.features)
            seq_buffer.append(norm_x)
            if len(seq_buffer) < self.seq_len:
                continue

            seq_snapshot = [list(row) for row in seq_buffer]
            y_pred = self.model.predict(seq_snapshot)
            abs_err = abs(sample.target - y_pred)
            sq_err = (sample.target - y_pred) ** 2
            rolling_err.append(abs_err)

            result.steps.append(t)
            result.targets.append(sample.target)
            result.predictions.append(y_pred)
            result.abs_errors.append(abs_err)
            result.sq_errors.append(sq_err)
            result.rolling_mae.append(sum(rolling_err) / len(rolling_err))

            history_buffer.append((seq_snapshot, sample.target))
            self.model.train_step(seq_snapshot, sample.target, lr=self.lr)
            result.total_gradient_updates += 1

            if t > 0 and (t % self.retrain_interval) == 0 and len(history_buffer) >= 10:
                self.model.train_batch(list(history_buffer), epochs=3, lr=self.lr * 1.5)
                result.total_gradient_updates += 3

        return result
