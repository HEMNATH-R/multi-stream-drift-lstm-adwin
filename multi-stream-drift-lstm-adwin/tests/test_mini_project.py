"""Unit and integration tests for Multi-Stream Concept Drift (LSTM + ADWIN)."""

from __future__ import annotations

import os
import random
import tempfile
import unittest

from src.adapter import (
    MultiStreamSelfAdaptiveRunner,
    PeriodicRetrainRunner,
    StaticBaselineRunner,
)
from src.adwin import ADWIN
from src.lstm_model import PurePythonLSTM
from src.stream_generator import MultiStreamDriftGenerator
from src.visualize import generate_html_report


class TestADWIN(unittest.TestCase):
    def test_stationary_stream_no_false_drift(self) -> None:
        rng = random.Random(123)
        adwin = ADWIN(delta=0.002)
        drifts = 0
        for _ in range(300):
            if adwin.update(rng.gauss(0.0, 0.1)):
                drifts += 1
        self.assertEqual(drifts, 0)
        self.assertEqual(adwin.width, 300)

    def test_sudden_shift_detected_and_window_shrinks(self) -> None:
        rng = random.Random(7)
        adwin = ADWIN(delta=0.005, min_window_length=16, min_subwindow_length=6)
        for _ in range(120):
            adwin.update(rng.gauss(0.0, 0.08))

        detected_at = None
        for idx in range(60):
            if adwin.update(rng.gauss(2.5, 0.08)):
                detected_at = idx
                break

        self.assertIsNotNone(detected_at)
        self.assertLess(detected_at, 30)
        self.assertLess(adwin.width, 140)


class TestPurePythonLSTM(unittest.TestCase):
    def test_bptt_gradients_match_finite_differences(self) -> None:
        model = PurePythonLSTM(input_dim=2, hidden_dim=3, seed=99)
        seq = [[0.4, -0.2], [0.1, 0.7], [-0.5, 0.3]]
        target = 0.65

        _, dW, db, dW_y, db_y = model.compute_gradients(seq, target)
        eps = 1e-6

        # Check readout bias
        orig = model.b_y
        model.b_y = orig + eps
        l_plus = 0.5 * (model.predict(seq) - target) ** 2
        model.b_y = orig - eps
        l_minus = 0.5 * (model.predict(seq) - target) ** 2
        model.b_y = orig
        self.assertAlmostEqual(db_y, (l_plus - l_minus) / (2 * eps), places=5)

        # Check readout weight
        orig_w = model.W_y[1]
        model.W_y[1] = orig_w + eps
        l_plus = 0.5 * (model.predict(seq) - target) ** 2
        model.W_y[1] = orig_w - eps
        l_minus = 0.5 * (model.predict(seq) - target) ** 2
        model.W_y[1] = orig_w
        self.assertAlmostEqual(dW_y[1], (l_plus - l_minus) / (2 * eps), places=5)

        # Check all 4 LSTM gates (one weight & one bias each)
        for gate in model.GATES:
            orig_gw = model.W[gate][1][2]
            model.W[gate][1][2] = orig_gw + eps
            l_plus = 0.5 * (model.predict(seq) - target) ** 2
            model.W[gate][1][2] = orig_gw - eps
            l_minus = 0.5 * (model.predict(seq) - target) ** 2
            model.W[gate][1][2] = orig_gw
            self.assertAlmostEqual(
                dW[gate][1][2], (l_plus - l_minus) / (2 * eps), places=5
            )

            orig_gb = model.b[gate][0]
            model.b[gate][0] = orig_gb + eps
            l_plus = 0.5 * (model.predict(seq) - target) ** 2
            model.b[gate][0] = orig_gb - eps
            l_minus = 0.5 * (model.predict(seq) - target) ** 2
            model.b[gate][0] = orig_gb
            self.assertAlmostEqual(
                db[gate][0], (l_plus - l_minus) / (2 * eps), places=5
            )


class TestEndToEndMultiStreamAdaptation(unittest.TestCase):
    def test_adaptive_outperforms_baselines_and_generates_report(self) -> None:
        gen = MultiStreamDriftGenerator(seed=42)
        samples = gen.generate(num_steps=900)

        def factory() -> PurePythonLSTM:
            return PurePythonLSTM(input_dim=3, hidden_dim=10, lr=0.015, seed=42)

        static_res = StaticBaselineRunner(model_factory=factory, seq_len=6).run(samples)
        periodic_res = PeriodicRetrainRunner(model_factory=factory, seq_len=6).run(samples)
        adapt_res = MultiStreamSelfAdaptiveRunner(
            model_factory=factory, seq_len=6, base_lr=0.015, boost_lr=0.033
        ).run(samples)

        s_mae = static_res.summary(warmup_steps=100)["mae"]
        p_mae = periodic_res.summary(warmup_steps=100)["mae"]
        a_mae = adapt_res.summary(warmup_steps=100)["mae"]

        self.assertGreater(len(adapt_res.adaptation_events), 0)
        self.assertLess(a_mae, s_mae * 0.65)
        self.assertLess(a_mae, p_mae)

        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = os.path.join(tmpdir, "report.html")
            out = generate_html_report(
                samples=samples,
                results=[static_res, periodic_res, adapt_res],
                drift_events=gen.drift_schedule,
                output_path=report_file,
                warmup_steps=100,
            )
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 2000)


if __name__ == "__main__":
    unittest.main()
