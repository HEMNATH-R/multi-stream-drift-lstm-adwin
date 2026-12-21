"""Self-contained SVG + HTML report generator for multi-stream drift results."""

from __future__ import annotations

import html
import os
from typing import Dict, List, Sequence, Tuple

from src.adapter import RunResult
from src.stream_generator import DriftEvent, StreamSample


def _polyline_points(
    xs: Sequence[float],
    ys: Sequence[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    pad_l: float,
    pad_t: float,
    plot_w: float,
    plot_h: float,
    stride: int = 1,
) -> str:
    x_span = max(1e-9, x_max - x_min)
    y_span = max(1e-9, y_max - y_min)
    pts: List[str] = []
    for idx in range(0, len(xs), stride):
        px = pad_l + ((xs[idx] - x_min) / x_span) * plot_w
        py = pad_t + plot_h - ((ys[idx] - y_min) / y_span) * plot_h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_svg_chart(
    title: str,
    series: List[Tuple[str, str, Sequence[float], Sequence[float]]],
    drift_events: Sequence[DriftEvent],
    detected_markers: Sequence[int],
    y_label: str,
    width: int = 960,
    height: int = 270,
    stride: int = 2,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 20, 34, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [x for _, _, xs, _ in series for x in xs]
    all_y = [y for _, _, _, ys in series for y in ys]
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    if abs(y_max - y_min) < 1e-6:
        y_min -= 1.0
        y_max += 1.0
    pad_y = 0.08 * (y_max - y_min)
    y_min -= pad_y
    y_max += pad_y

    x_span = max(1e-9, x_max - x_min)
    y_span = max(1e-9, y_max - y_min)

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:10px;border:1px solid #1e293b;">',
        f'<text x="{pad_l}" y="21" fill="#e2e8f0" font-size="13" font-weight="600">{html.escape(title)}</text>',
    ]

    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = pad_t + plot_h * (1.0 - frac)
        val = y_min + frac * y_span
        parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{val:.2f}</text>'
        )

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = pad_l + plot_w * frac
        t_val = int(x_min + frac * x_span)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">t={t_val}</text>'
        )

    # Ground truth drift regions / vertical markers
    for ev in drift_events:
        x0 = pad_l + ((ev.step - x_min) / x_span) * plot_w
        x1 = pad_l + ((ev.end_step - x_min) / x_span) * plot_w
        if ev.end_step > ev.step:
            parts.append(
                f'<rect x="{x0:.1f}" y="{pad_t}" width="{max(2.0, x1 - x0):.1f}" height="{plot_h}" fill="#f59e0b" fill-opacity="0.10"/>'
            )
        parts.append(
            f'<line x1="{x0:.1f}" y1="{pad_t}" x2="{x0:.1f}" y2="{pad_t + plot_h}" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="4,3"/>'
        )

    # ADWIN detection markers
    for d_step in detected_markers:
        if x_min <= d_step <= x_max:
            dx = pad_l + ((d_step - x_min) / x_span) * plot_w
            parts.append(
                f'<line x1="{dx:.1f}" y1="{pad_t}" x2="{dx:.1f}" y2="{pad_t + plot_h}" stroke="#22d3ee" stroke-width="1.2" stroke-dasharray="2,2"/>'
            )

    # Data series
    legend_x = pad_l + 260
    for name, color, xs, ys in series:
        pts = _polyline_points(
            xs, ys, x_min, x_max, y_min, y_max, pad_l, pad_t, plot_w, plot_h, stride=stride
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>'
        )
        parts.append(
            f'<rect x="{legend_x}" y="12" width="10" height="10" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 14}" y="21" fill="#cbd5e1" font-size="11">{html.escape(name)}</text>'
        )
        legend_x += max(95, len(name) * 7 + 26)

    parts.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})" text-anchor="middle" fill="#94a3b8" font-size="10">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_report(
    samples: Sequence[StreamSample],
    results: Sequence[RunResult],
    drift_events: Sequence[DriftEvent],
    output_path: str,
    warmup_steps: int = 120,
) -> str:
    """Write a standalone HTML report visualizing streams, drifts, and model comparisons."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    proposed = next(
        (r for r in results if "ADWIN" in r.name), results[-1]
    )
    proposed_stats = proposed.summary(warmup_steps=warmup_steps)

    # Chart 1: Multi-stream signals
    steps_all = [float(s.step) for s in samples]
    stream_series = [
        ("Thermal (S0)", "#38bdf8", steps_all, [s.features[0] for s in samples]),
        ("Load (S1)", "#a78bfa", steps_all, [s.features[1] for s in samples]),
        ("Vibration (S2)", "#34d399", steps_all, [s.features[2] for s in samples]),
    ]
    all_stream_detections = sorted(
        {pt for pts in proposed.stream_drift_points.values() for pt in pts}
    )
    chart_streams = _render_svg_chart(
        "1. Multi-Stream Inputs (Amber = True Drift, Cyan = ADWIN Stream Detections)",
        stream_series,
        drift_events,
        all_stream_detections,
        "Signal Value",
        stride=3,
    )

    # Chart 2: Rolling MAE comparison
    palette = ["#f87171", "#facc15", "#22d3ee"]
    mae_series = [
        (
            r.name,
            palette[idx % len(palette)],
            [float(s) for s in r.steps],
            r.rolling_mae,
        )
        for idx, r in enumerate(results)
    ]
    chart_mae = _render_svg_chart(
        "2. Prequential Rolling MAE (30-step window, Cyan = ADWIN Error Drift Triggers)",
        mae_series,
        drift_events,
        proposed.error_drift_points,
        "Rolling MAE",
        stride=2,
    )

    # Chart 3: Target vs Proposed Prediction
    pred_series = [
        ("True Target y_t", "#94a3b8", [float(s) for s in proposed.steps], proposed.targets),
        ("ADWIN+LSTM Pred", "#34d399", [float(s) for s in proposed.steps], proposed.predictions),
    ]
    chart_pred = _render_svg_chart(
        "3. Target vs ADWIN + LSTM Prediction Over Concept Transitions",
        pred_series,
        drift_events,
        proposed.error_drift_points,
        "Target y_t",
        stride=3,
    )

    # Summary rows
    summary_rows = []
    for r in results:
        st = r.summary(warmup_steps=warmup_steps)
        highlight = ' style="background:#0f2942;"' if r is proposed else ""
        summary_rows.append(
            f"<tr{highlight}>"
            f"<td><strong>{html.escape(r.name)}</strong></td>"
            f"<td>{st['mae']:.4f}</td>"
            f"<td>{st['rmse']:.4f}</td>"
            f"<td>{st['peak_rolling_mae']:.4f}</td>"
            f"<td>{int(st['drift_detections'])}</td>"
            f"<td>{int(st['stream_detections'])}</td>"
            f"<td>{int(st['gradient_updates'])}</td>"
            f"</tr>"
        )

    event_rows = []
    for ev in proposed.adaptation_events:
        streams_str = ", ".join(f"S{s}" for s in ev.drifted_streams) if ev.drifted_streams else "Global Error"
        event_rows.append(
            f"<tr>"
            f"<td>t={ev.step}</td>"
            f"<td>{html.escape(ev.trigger_type)}</td>"
            f"<td>{html.escape(streams_str)}</td>"
            f"<td>{ev.pre_error_mae:.4f}</td>"
            f"<td>{ev.adwin_error_width}</td>"
            f"<td>{ev.lr_applied:.4f}</td>"
            f"</tr>"
        )

    gt_rows = []
    for g in drift_events:
        s_str = ", ".join(f"S{s}" for s in g.stream_ids)
        span = f"t={g.step}" if g.step == g.end_step else f"t={g.step}..{g.end_step}"
        gt_rows.append(
            f"<tr><td>{span}</td><td>{html.escape(g.drift_type)}</td>"
            f"<td>{html.escape(s_str)}</td><td>{html.escape(g.description)}</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Multi-Stream Concept Drift Self-Adaptation (LSTM + ADWIN)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #020617; color: #e2e8f0; margin: 0; padding: 28px; line-height: 1.5; }}
  .container {{ max-width: 1020px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; color: #f8fafc; }}
  .sub {{ color: #94a3b8; margin-bottom: 22px; font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 14px 16px; }}
  .kpi-label {{ font-size: 12px; color: #94a3b8; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; color: #22d3ee; margin-top: 4px; }}
  .chart {{ margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; background: #0f172a; border-radius: 10px;
           overflow: hidden; border: 1px solid #1e293b; margin-bottom: 22px; font-size: 13px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #1e293b; }}
  th {{ background: #1e293b; color: #cbd5e1; font-weight: 600; }}
  h2 {{ font-size: 16px; margin: 22px 0 10px 0; color: #f1f5f9; }}
</style>
</head>
<body>
<div class="container">
  <h1>Multi-Stream Concept Drift Self-Adaptation Using LSTM &amp; ADWIN</h1>
  <div class="sub">Prequential evaluation across {len(samples)} time steps and 3 correlated streams (post-warmup from t={warmup_steps}).</div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-label">ADWIN+LSTM MAE</div><div class="kpi-val">{proposed_stats['mae']:.4f}</div></div>
    <div class="kpi"><div class="kpi-label">ADWIN+LSTM RMSE</div><div class="kpi-val">{proposed_stats['rmse']:.4f}</div></div>
    <div class="kpi"><div class="kpi-label">Error Drift Triggers</div><div class="kpi-val">{int(proposed_stats['drift_detections'])}</div></div>
    <div class="kpi"><div class="kpi-label">Stream Drift Triggers</div><div class="kpi-val">{int(proposed_stats['stream_detections'])}</div></div>
  </div>

  <div class="chart">{chart_streams}</div>
  <div class="chart">{chart_mae}</div>
  <div class="chart">{chart_pred}</div>

  <h2>Benchmark Comparison (Post-Warmup)</h2>
  <table>
    <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>Peak Rolling MAE</th><th>Error Drifts</th><th>Stream Drifts</th><th>Gradient Updates</th></tr></thead>
    <tbody>{''.join(summary_rows)}</tbody>
  </table>

  <h2>Injected Multi-Stream Drift Schedule (Ground Truth)</h2>
  <table>
    <thead><tr><th>Window</th><th>Drift Type</th><th>Streams</th><th>Description</th></tr></thead>
    <tbody>{''.join(gt_rows)}</tbody>
  </table>

  <h2>Self-Adaptation Event Log (ADWIN + LSTM)</h2>
  <table>
    <thead><tr><th>Step</th><th>Trigger</th><th>Source</th><th>Pre-Adapt MAE</th><th>Error Window</th><th>Applied LR</th></tr></thead>
    <tbody>{''.join(event_rows) if event_rows else '<tr><td colspan="6">No drift events triggered.</td></tr>'}</tbody>
  </table>
</div>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return output_path
