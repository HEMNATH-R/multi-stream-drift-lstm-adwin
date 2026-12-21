"""CLI entry point for Multi-Stream Concept Drift Self-Adaptation (LSTM + ADWIN)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Callable, List

from src.adapter import (
    MultiStreamSelfAdaptiveRunner,
    PeriodicRetrainRunner,
    RunResult,
    SequenceModel,
    StaticBaselineRunner,
)
from src.lstm_model import PurePythonLSTM
from src.stream_generator import MultiStreamDriftGenerator
from src.visualize import generate_html_report


def build_model_factory(
    backend: str, input_dim: int, hidden_dim: int, lr: float, seed: int
) -> Callable[[], SequenceModel]:
    if backend == "torch":
        from src.lstm_torch import TorchLSTMWrapper

        return lambda: TorchLSTMWrapper(
            input_dim=input_dim, hidden_dim=hidden_dim, lr=lr, seed=seed
        )
    return lambda: PurePythonLSTM(
        input_dim=input_dim, hidden_dim=hidden_dim, lr=lr, seed=seed
    )


def save_csv_trace(results: List[RunResult], csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    steps = results[0].steps
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = ["step", "target"]
        for r in results:
            tag = r.name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
            header.extend([f"{tag}_pred", f"{tag}_rolling_mae"])
        writer.writerow(header)

        for idx, step in enumerate(steps):
            row: List[object] = [step, f"{results[0].targets[idx]:.6f}"]
            for r in results:
                row.extend([f"{r.predictions[idx]:.6f}", f"{r.rolling_mae[idx]:.6f}"])
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Stream Concept Drift Self-Adaptation Using LSTM and ADWIN"
    )
    parser.add_argument("--steps", type=int, default=1800, help="Number of stream steps")
    parser.add_argument("--seq-len", type=int, default=8, help="LSTM sequence window length")
    parser.add_argument("--hidden-dim", type=int, default=14, help="LSTM hidden dimension")
    parser.add_argument("--lr", type=float, default=0.015, help="Base Adam learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--backend",
        choices=("pure", "torch"),
        default="pure",
        help="LSTM backend: pure Python (default, zero deps) or PyTorch",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated metrics, CSV trace, and HTML report",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    generator = MultiStreamDriftGenerator(seed=args.seed)
    samples = generator.generate(num_steps=args.steps)
    model_factory = build_model_factory(
        backend=args.backend,
        input_dim=3,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        seed=args.seed,
    )

    static_runner = StaticBaselineRunner(
        model_factory=model_factory, seq_len=args.seq_len, lr=args.lr
    )
    periodic_runner = PeriodicRetrainRunner(
        model_factory=model_factory, seq_len=args.seq_len, lr=args.lr
    )
    adaptive_runner = MultiStreamSelfAdaptiveRunner(
        model_factory=model_factory,
        seq_len=args.seq_len,
        base_lr=args.lr,
        boost_lr=args.lr * 2.2,
    )

    results = [
        static_runner.run(samples),
        periodic_runner.run(samples),
        adaptive_runner.run(samples),
    ]
    elapsed = time.perf_counter() - t0

    warmup_eval = 120
    print("=" * 78)
    print(" Multi-Stream Concept Drift Self-Adaptation Using LSTM & ADWIN")
    print(f" Backend: {args.backend} | Steps: {args.steps} | SeqLen: {args.seq_len} | Elapsed: {elapsed:.2f}s")
    print("=" * 78)
    print(
        f"{'Model':<32} {'MAE':>8} {'RMSE':>8} {'PeakMAE':>9} {'ErrDrifts':>10} {'Updates':>9}"
    )
    print("-" * 78)

    summary_payload = {}
    for res in results:
        st = res.summary(warmup_steps=warmup_eval)
        summary_payload[res.name] = st
        print(
            f"{res.name:<32} {st['mae']:>8.4f} {st['rmse']:>8.4f} "
            f"{st['peak_rolling_mae']:>9.4f} {int(st['drift_detections']):>10d} "
            f"{int(st['gradient_updates']):>9d}"
        )

    static_mae = summary_payload["Static LSTM (No Adaptation)"]["mae"]
    periodic_mae = summary_payload["Periodic Retrain LSTM"]["mae"]
    adapt_mae = summary_payload["ADWIN + LSTM (Self-Adaptive)"]["mae"]
    print("-" * 78)
    if static_mae > 0:
        print(
            f"MAE Reduction vs Static LSTM:   {100.0 * (static_mae - adapt_mae) / static_mae:.1f}%"
        )
    if periodic_mae > 0:
        print(
            f"MAE Reduction vs Periodic LSTM: {100.0 * (periodic_mae - adapt_mae) / periodic_mae:.1f}%"
        )

    proposed = results[-1]
    print("\nDetected Self-Adaptation Triggers (ADWIN + LSTM):")
    for ev in proposed.adaptation_events:
        src = ",".join(f"S{s}" for s in ev.drifted_streams) if ev.drifted_streams else "GlobalErr"
        print(
            f"  - t={ev.step:<4d} | {ev.trigger_type:<12s} | src={src:<9s} | "
            f"pre_MAE={ev.pre_error_mae:.3f} | win={ev.adwin_error_width:<3d} | lr={ev.lr_applied:.4f}"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    report_path = generate_html_report(
        samples=samples,
        results=results,
        drift_events=generator.drift_schedule,
        output_path=os.path.join(args.output_dir, "report.html"),
        warmup_steps=warmup_eval,
    )
    csv_path = os.path.join(args.output_dir, "metrics_trace.csv")
    save_csv_trace(results, csv_path)

    json_path = os.path.join(args.output_dir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "config": vars(args),
                "elapsed_seconds": round(elapsed, 3),
                "ground_truth_drifts": generator.get_ground_truth_markers(),
                "summary": summary_payload,
                "adaptation_events": [vars(ev) for ev in proposed.adaptation_events],
            },
            fh,
            indent=2,
        )

    print(f"\nArtifacts written to: {os.path.abspath(args.output_dir)}")
    print(f"  - Visual Report : {os.path.abspath(report_path)}")
    print(f"  - Metrics CSV   : {os.path.abspath(csv_path)}")
    print(f"  - Summary JSON  : {os.path.abspath(json_path)}")


if __name__ == "__main__":
    main()
