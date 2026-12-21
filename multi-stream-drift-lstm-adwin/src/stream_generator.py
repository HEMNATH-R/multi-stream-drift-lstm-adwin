"""Multi-stream non-stationary data generator with diverse concept drifts.

Simulates 3 coupled sensor/telemetry streams (Thermal, Load, Vibration) and a
joint operational target signal y_t. Injects asynchronous and simultaneous
concept drifts across streams:
  1. Sudden (Abrupt) drift
  2. Gradual drift
  3. Incremental drift
  4. Simultaneous multi-stream + recurring drift
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List


@dataclass
class DriftEvent:
    """Ground-truth metadata for an injected concept drift."""

    step: int
    end_step: int
    stream_ids: List[int]
    drift_type: str
    description: str


@dataclass
class StreamSample:
    """Single time-step emission across all streams and the target."""

    step: int
    features: List[float]  # [x_0, x_1, x_2]
    target: float          # Next-step coupled target y_{t}
    regime_id: int
    active_drifts: List[str]


class MultiStreamDriftGenerator:
    """Generates correlated multi-stream time series with scheduled concept drifts."""

    STREAM_NAMES = ("thermal_stream", "load_stream", "vibration_stream")

    def __init__(self, seed: int = 42, noise_std: float = 0.05) -> None:
        self.rng = random.Random(seed)
        self.noise_std = noise_std
        self.drift_schedule: List[DriftEvent] = [
            DriftEvent(
                step=350,
                end_step=350,
                stream_ids=[0],
                drift_type="sudden",
                description="Stream 0 (Thermal) sudden offset & coupling inversion",
            ),
            DriftEvent(
                step=700,
                end_step=880,
                stream_ids=[1],
                drift_type="gradual",
                description="Stream 1 (Load) gradual transition to high-frequency regime",
            ),
            DriftEvent(
                step=1050,
                end_step=1280,
                stream_ids=[2],
                drift_type="incremental",
                description="Stream 2 (Vibration) incremental calibration & weight drift",
            ),
            DriftEvent(
                step=1450,
                end_step=1450,
                stream_ids=[0, 1, 2],
                drift_type="multi_sudden_recurring",
                description="Simultaneous multi-stream shift + recurring thermal pattern",
            ),
        ]

    def _gauss(self, std: float) -> float:
        return self.rng.gauss(0.0, std)

    def generate(self, num_steps: int = 1800) -> List[StreamSample]:
        """Generate `num_steps` ordered samples across 3 correlated streams."""
        samples: List[StreamSample] = []

        # Autoregressive state per stream for temporal continuity (suited for LSTM)
        s0_prev, s1_prev, s2_prev = 0.0, 0.0, 0.0

        for t in range(num_steps):
            # --- Stream 0: Thermal ---
            if t < 350:
                # Concept A: gentle sinusoidal + AR(1)
                s0_raw = 0.55 * s0_prev + 0.45 * math.sin(2.0 * math.pi * t / 48.0)
            elif t < 1450:
                # Sudden drift at t=350: upward baseline shift + faster oscillation
                s0_raw = 0.50 * s0_prev + 0.85 + 0.60 * math.cos(2.0 * math.pi * t / 24.0)
            else:
                # Recurring thermal pattern with modest scale change
                s0_raw = 0.55 * s0_prev - 0.35 + 0.55 * math.sin(2.0 * math.pi * t / 48.0)
            s0 = s0_raw + self._gauss(self.noise_std)

            # --- Stream 1: Load ---
            regime_1_old = 0.45 * s1_prev + 0.50 * math.sin(2.0 * math.pi * t / 60.0)
            regime_1_new = 0.40 * s1_prev + 0.70 + 0.65 * math.sin(2.0 * math.pi * t / 18.0)
            if t < 700:
                s1 = regime_1_old
            elif t <= 880:
                # Gradual drift: probabilistic/smooth sigmoid mixing
                alpha = 1.0 / (1.0 + math.exp(-0.045 * (t - 790)))
                use_new = self.rng.random() < alpha
                s1 = regime_1_new if use_new else regime_1_old
            elif t < 1450:
                s1 = regime_1_new
            else:
                # Multi-stream shift at t=1450
                s1 = 0.50 * s1_prev - 0.60 + 0.70 * math.cos(2.0 * math.pi * t / 20.0)
            s1 += self._gauss(self.noise_std)

            # --- Stream 2: Vibration ---
            if t < 1050:
                s2_raw = 0.40 * s2_prev + 0.35 * math.sin(2.0 * math.pi * t / 32.0)
            elif t <= 1280:
                # Incremental linear drift in mean and amplitude
                prog = (t - 1050) / 230.0
                s2_raw = (
                    0.45 * s2_prev
                    + 0.90 * prog
                    + (0.35 + 0.40 * prog) * math.sin(2.0 * math.pi * t / 22.0)
                )
            elif t < 1450:
                s2_raw = 0.45 * s2_prev + 0.90 + 0.75 * math.sin(2.0 * math.pi * t / 22.0)
            else:
                s2_raw = 0.35 * s2_prev - 0.40 + 0.65 * math.sin(2.0 * math.pi * t / 14.0)
            s2 = s2_raw + self._gauss(self.noise_std)

            # --- Coupled Target P(y | x_0, x_1, x_2, history) ---
            # Concept drift also changes the functional mapping from streams -> target!
            if t < 350:
                regime = 0
                y = 0.55 * s0 + 0.35 * s1 + 0.25 * s2 + 0.15 * s0_prev
            elif t < 700:
                regime = 1
                # Thermal coupling inverts sign after sudden drift at t=350
                y = -0.60 * s0 + 0.40 * s1 + 0.25 * s2 + 0.20 * s1_prev
            elif t < 1050:
                regime = 2
                # Load becomes dominant after gradual drift
                alpha = min(1.0, max(0.0, (t - 700) / 180.0))
                y_pre = -0.60 * s0 + 0.40 * s1 + 0.25 * s2
                y_post = -0.35 * s0 + 0.75 * s1 + 0.20 * s2 + 0.15 * math.tanh(s0 * s1)
                y = (1.0 - alpha) * y_pre + alpha * y_post
            elif t < 1450:
                regime = 3
                # Incremental vibration influence grows
                prog = min(1.0, (t - 1050) / 230.0)
                w2 = 0.20 + 0.55 * prog
                y = -0.30 * s0 + 0.55 * s1 + w2 * s2 + 0.15 * s2_prev
            else:
                regime = 4
                # Simultaneous shift in all stream weights
                y = 0.65 * s0 - 0.55 * s1 + 0.50 * s2 + 0.20 * (s0 * s2)

            y += self._gauss(self.noise_std * 0.6)

            active_drifts = [
                ev.drift_type
                for ev in self.drift_schedule
                if ev.step <= t <= ev.end_step
            ]

            samples.append(
                StreamSample(
                    step=t,
                    features=[s0, s1, s2],
                    target=y,
                    regime_id=regime,
                    active_drifts=active_drifts,
                )
            )

            s0_prev, s1_prev, s2_prev = s0, s1, s2

        return samples

    def get_ground_truth_markers(self) -> List[Dict[str, object]]:
        """Return serializable drift events for reporting and evaluation."""
        return [
            {
                "step": ev.step,
                "end_step": ev.end_step,
                "stream_ids": ev.stream_ids,
                "drift_type": ev.drift_type,
                "description": ev.description,
            }
            for ev in self.drift_schedule
        ]
