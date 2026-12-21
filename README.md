# Multi-Stream Concept Drift Self-Adaptation Using LSTM and ADWIN

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Pure%20Python%20(Optional%20PyTorch)-informational.svg)](requirements.txt)

A complete machine learning mini project for **online multi-stream time-series forecasting under non-stationary concept drift**, combining **Long Short-Term Memory (LSTM)** sequence modeling with **ADWIN (Adaptive Windowing)** drift detection and an automated **self-adaptation loop**.

---

## Table of Contents
1. [Abstract & Problem Statement](#1-abstract--problem-statement)
2. [System Architecture](#2-system-architecture)
3. [Mathematical Foundations](#3-mathematical-foundations)
4. [Algorithm](#4-algorithm)
5. [Key Code Segments](#5-key-code-segments)
6. [Repository Structure](#6-repository-structure)
7. [Experimental Results](#7-experimental-results)
8. [Installation & How to Run](#8-installation--how-to-run)

---

## 1. Abstract & Problem Statement

In real-world streaming domains—such as IoT sensor arrays, smart power grids, industrial telemetry, and financial markets—multiple correlated data streams evolve continuously over time. Models deployed on these streams face two forms of non-stationarity:

- **Covariate / Virtual Drift** ($P(\mathbf{x}_t)$): Individual streams shift independently due to sensor recalibration, workload bursts, or regime changes.
- **Real Concept Drift** ($P(y_t \mid \mathbf{x}_{t-L+1:t})$): The underlying mapping between multi-stream history and the target variable changes through **sudden**, **gradual**, **incremental**, or **recurring** transitions.

A static model suffers permanent accuracy degradation after the first drift, while blind periodic retraining wastes updates during stable periods and reacts late to abrupt shifts. This project implements a **closed-loop self-adaptation framework** that monitors both per-stream distributions and global prediction residuals via **ADWIN**, and dynamically adapts the **LSTM** predictor on demand.

---

## 2. System Architecture

```mermaid
flowchart LR
    S0["Stream 0: Thermal"] --> N["Adaptive Stream Normalizer"]
    S1["Stream 1: Load"] --> N
    S2["Stream 2: Vibration"] --> N
    S0 --> E0["EWMA + ADWIN (S0)"]
    S1 --> E1["EWMA + ADWIN (S1)"]
    S2 --> E2["EWMA + ADWIN (S2)"]
    N --> W["Sliding Sequence Window (L=8)"]
    W --> LSTM["LSTM Predictor (BPTT + Adam)"]
    LSTM --> ERR["Residual |y_t - y_hat_t|"]
    ERR --> AE["Directional Error ADWIN"]
    E0 & E1 & E2 -->|Covariate Drift| ADAPT["Self-Adaptation Engine"]
    AE -->|Error Increase Drift| ADAPT
    ADAPT -->|Prune Stale Replay & Boost LR| LSTM
```

### Core Modules
| Module | Responsibility |
|---|---|
| `src/adwin.py` | Exponential-histogram ADWIN detector with variance-aware cut bound & drift direction (`+1` / `-1`). |
| `src/stream_generator.py` | Simulates 3 correlated streams (`thermal_stream`, `load_stream`, `vibration_stream`) with 4 drift regimes. |
| `src/lstm_model.py` | Zero-dependency Pure-Python LSTM with exact BPTT, Adam optimizer, forget-gate bias `1.0`, and gradient clipping. |
| `src/lstm_torch.py` | Optional `torch.nn.LSTM` backend (`--backend torch`) matching the same API. |
| `src/adapter.py` | `MultiStreamSelfAdaptiveRunner`, `StaticBaselineRunner`, and `PeriodicRetrainRunner`. |
| `src/visualize.py` | Generates an offline interactive SVG + HTML dashboard (`outputs/report.html`). |

---

## 3. Mathematical Foundations

### 3.1 LSTM Cell Equations
At each step $t$ inside a sequence window of length $L$, let $z_t = [h_{t-1}; x_t] \in \mathbb{R}^{H + d}$:

$$
\begin{aligned}
i_t &= \sigma(W_i z_t + b_i), &
f_t &= \sigma(W_f z_t + b_f), \\
\tilde{c}_t &= \tanh(W_g z_t + b_g), &
o_t &= \sigma(W_o z_t + b_o), \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, &
h_t &= o_t \odot \tanh(c_t), \\
\hat{y}_t &= W_y h_L + b_y.
\end{aligned}
$$

### 3.2 ADWIN Cut Criterion (Bifet & Gavaldà, 2007)
Given a variable-length window $W$ of size $n = n_0 + n_1$ split into older prefix $W_0$ (mean $\hat{\mu}_0$) and newer suffix $W_1$ (mean $\hat{\mu}_1$), ADWIN drops $W_0$ whenever:

$$
|\hat{\mu}_0 - \hat{\mu}_1| \ge \epsilon_{\text{cut}}, \qquad
\epsilon_{\text{cut}} = \sqrt{\frac{2}{m} \sigma_W^2 \ln\frac{2n}{\delta}} + \frac{2}{3m} \ln\frac{2n}{\delta}, \qquad
m = \frac{1}{\frac{1}{n_0} + \frac{1}{n_1}}.
$$

To avoid false alarms on post-recovery error drops, the global error monitor triggers LSTM adaptation **only when error increases** ($\hat{\mu}_1 > \hat{\mu}_0$, i.e. `drift_direction > 0`). Per-stream ADWINs track EWMA-smoothed stream levels so stationary periodic oscillations do not trigger spurious drift events.

---

## 4. Algorithm

**Algorithm: Multi-Stream Concept Drift Self-Adaptation (`LSTM + ADWIN`)**

1. **Initialize**:
   - LSTM parameters $\theta$ (forget-gate bias $b_f = 1.0$) and Adam moments $(m, v)$
   - Per-stream `ADWIN` detectors $\{A_s\}_{s=1}^S$ and global error detector $A_{\text{err}}$
   - Sequence buffer $Q$ of capacity $L$, replay buffer $R$ of capacity $C$, `cooldown = 0`
2. **For each incoming multi-stream sample** $(\mathbf{x}_t, y_t)$:
   1. **Normalize & Buffer**: Normalize $\mathbf{x}_t$ with adaptive per-stream z-score statistics and append to $Q$.
   2. **Stream Covariate Check**: Update each stream's EWMA level $\bar{x}_{t,s}$ and feed into $A_s$. Record any stream $s$ where $A_s$ fires (and reset $A_s$ with a cooldown).
   3. **Prequential Prediction (Test-Then-Train)**: Once $|Q| = L$, predict $\hat{y}_t = \text{LSTM}_{\theta}(Q)$ and compute residual $e_t = |y_t - \hat{y}_t|$.
   4. **Concept Drift Check**: Update $A_{\text{err}}(e_t)$.
   5. **Append Experience**: Push $(Q, y_t)$ to replay buffer $R$.
   6. **Self-Adaptation Response**:
      - **If $A_{\text{err}}$ detects an error increase** (`drift_direction > 0`):
        1. Prune stale pre-drift entries from $R$, retaining only the recent post-drift window.
        2. Run mini-batch replay epochs on fresh samples with boosted learning rate $\eta_{\text{boost}}$.
        3. Reset $A_{\text{err}}$ and set `cooldown` for smooth learning-rate decay back to $\eta_{\text{base}}$.
      - **Else if one or more stream ADWINs $A_s$ fired**:
        1. Run a lightweight replay burst on recent samples with $\eta = 1.5\,\eta_{\text{base}}$.
   7. **Online Step**: Perform incremental BPTT + Adam update on $(Q, y_t)$ using the scheduled learning rate (plus 1 mini-replay batch if in cooldown).

---

## 5. Key Code Segments

### 5.1 ADWIN Variance-Aware Hoeffding Cut (`src/adwin.py`)
```python
def _hoeffding_cut_exceeded(self, n0: int, mean0: float, n1: int, mean1: float) -> bool:
    if n0 < self.min_subwindow_length or n1 < self.min_subwindow_length:
        return False
    n = n0 + n1
    m = 1.0 / ((1.0 / n0) + (1.0 / n1))
    delta_prime = math.log(2.0 * n / self.delta)
    var = max(self.variance, 1e-9)
    eps_cut = math.sqrt((2.0 / m) * var * delta_prime) + (2.0 / (3.0 * m)) * delta_prime
    return abs(mean0 - mean1) >= eps_cut
```

### 5.2 Pure-Python LSTM Forward Gate Step (`src/lstm_model.py`)
```python
iv = _sigmoid(si)
fv = _sigmoid(sf)
gv = _tanh(sg)
ov = _sigmoid(so)
cn = fv * c[j] + iv * gv
tc = _tanh(cn)
hn = ov * tc
```

### 5.3 Multi-Stream Self-Adaptation Trigger (`src/adapter.py`)
```python
if t >= 40:
    if self.error_adwin.update(abs_err) and self.error_adwin.drift_direction > 0:
        error_drifted = True
        result.error_drift_points.append(t)

if error_drifted and (t - last_adapt_step) >= 10:
    keep_n = max(6, min(len(replay_buffer), self.error_adwin.width, 16))
    fresh_samples = list(replay_buffer)[-keep_n:]
    replay_buffer.clear()
    for item in fresh_samples:
        replay_buffer.append(item)

    self.model.train_batch(fresh_samples, epochs=self.replay_epochs, lr=self.boost_lr)
    cooldown_remaining = self.adapt_cooldown
    self.error_adwin.reset()
```

---

## 6. Repository Structure

```text
multi-stream-drift-lstm-adwin/
├── main.py                     # CLI runner, benchmark comparison & artifact export
├── requirements.txt            # Optional dependencies (torch, numpy, matplotlib)
├── README.md                   # Detailed project documentation
├── LICENSE                     # MIT License
├── .gitignore                  # Git ignore rules
├── src/
│   ├── __init__.py
│   ├── adwin.py                # ADWIN detector with exponential bucket compression
│   ├── stream_generator.py     # 3-stream simulator (sudden, gradual, incremental, recurring)
│   ├── lstm_model.py           # Zero-dependency Pure-Python LSTM (BPTT + Adam)
│   ├── lstm_torch.py           # Optional PyTorch nn.LSTM backend
│   ├── adapter.py              # Self-adaptation engine + Static & Periodic baselines
│   └── visualize.py            # Offline SVG + HTML interactive report generator
├── tests/
│   └── test_mini_project.py    # Unit tests (ADWIN, BPTT gradient check, end-to-end)
└── outputs/
    ├── report.html             # Generated interactive SVG report
    ├── metrics_trace.csv       # Step-by-step predictions and rolling MAE
    └── summary.json            # Benchmark metrics and detected drift log
```

---

## 7. Experimental Results

Benchmark over **1800 streaming steps** (`seq_len=8`, `hidden_dim=14`, `lr=0.015`, `seed=42`, evaluated post-warmup from `t=120`):

| Model | MAE | RMSE | Peak Rolling MAE | Error Drifts | Gradient Updates |
|---|---:|---:|---:|---:|---:|
| Static LSTM (No Adaptation) | 0.8318 | 1.0444 | 1.8889 | 0 | 153 |
| Periodic Retrain LSTM | 0.2515 | 0.3627 | 0.8787 | 0 | 1814 |
| **ADWIN + LSTM (Self-Adaptive)** | **0.2539** | **0.3474** | **0.6594** | **2** | **1902** |

- **69.5% MAE reduction** compared to Static LSTM.
- Lowest **RMSE (`0.3474`)** and lowest **Peak Rolling MAE (`0.6594`)** across drift spikes.
- Accurately pinpointed injected multi-stream drift regimes:
  - `t=366` (Stream 0 sudden drift), `t=397` (Global Error)
  - `t=814` (Stream 1 gradual drift)
  - `t=1131`, `t=1266` (Stream 2 incremental drift)
  - `t=1463` (Stream 2), `t=1486` (Global Error on simultaneous multi-stream shift)

---

## 8. Installation & How to Run

### Option A: Pure Python (Zero Dependencies)
```bash
git clone https://github.com/<your-username>/multi-stream-drift-lstm-adwin.git
cd multi-stream-drift-lstm-adwin

# Run unit & integration tests (ADWIN, BPTT gradient check, end-to-end)
python -m unittest discover -s tests -v

# Run full 1800-step benchmark and generate HTML report
python main.py --steps 1800 --seq-len 8 --hidden-dim 14 --seed 42
```

*(On Windows if `python` points to the Microsoft Store stub, invoke your installed Python 3 executable directly, e.g. `& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" main.py --steps 1800`.)*

### Option B: Optional PyTorch Backend
```bash
pip install -r requirements.txt
python main.py --backend torch --steps 1800
```

### Viewing the Visual Dashboard
Open `outputs/report.html` in any web browser to inspect the multi-stream telemetry plots, rolling MAE curves, target vs. prediction alignment, and adaptation event table.

## 9. Output:

<img width="1290" height="1001" alt="image" src="https://github.com/user-attachments/assets/d61cb70c-2922-4de1-b1ed-6efde50c8e79" />

<img width="1287" height="977" alt="image" src="https://github.com/user-attachments/assets/5d3d06e6-64d0-4719-ae2c-53a2936616b4" />

<img width="1288" height="472" alt="image" src="https://github.com/user-attachments/assets/96af3c3a-7718-4a62-ae99-2ff3ed49943a" />




## 10. Test cases:

<img width="1100" height="617" alt="image" src="https://github.com/user-attachments/assets/470c9692-98b1-4cbc-93ff-751f59fcbcef" />

## 11. References:

ADWIN Algorithm:
1. A. Bifet and R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing," in Proceedings of the 2007 SIAM International Conference on Data Mining (SDM), 2007, pp. 443–448.
Long Short-Term Memory (LSTM):
2. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.
LSTM Forget-Gate Bias Initialization:
3. F. A. Gers, J. Schmidhuber, and F. Cummins, "Learning to Forget: Continual Prediction with LSTM," Neural Computation, vol. 12, no. 10, pp. 2451–2471, 2000.
Concept Drift Adaptation Survey & Prequential Evaluation:
4. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A Survey on Concept Drift Adaptation," ACM Computing Surveys (CSUR), vol. 46, no. 4, pp. 1–37, 2014.
Adam Optimizer:
5. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in International Conference on Learning Representations (ICLR), 2015.
Online Variance / Welford Merging:
6. B. P. Welford, "Note on a Method for Calculating Corrected Sums of Squares and Products," Technometrics, vol. 4, no. 3, pp. 419–420, 1962; T. F. Chan, G. H. Golub, and R. J. LeVeque, "Updating Formulae and a Pairwise Algorithm for Computing Sample Variances," 1979.


## 12. Result:

The project demonstrates a self-adaptive approach for handling concept drift in multiple data streams using LSTM and ADWIN algorithms. LSTM provides sequential prediction, while ADWIN detects changes in incoming data. When drift occurs, the model can be adapted to new data patterns. This approach helps maintain reliable predictions in continuously changing environments.
