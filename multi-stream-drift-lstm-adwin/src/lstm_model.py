"""Pure-Python LSTM regressor with full BPTT and Adam optimizer.

Zero external dependencies so the mini project runs out-of-the-box on any
Python 3.10+ environment while exposing the same interface as the optional
PyTorch backend (`src/lstm_torch.py`).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _tanh(x: float) -> float:
    return math.tanh(x)


class PurePythonLSTM:
    """Many-to-one LSTM sequence model trained online with BPTT + Adam.

    Parameters
    ----------
    input_dim : int
        Number of input streams/features per time step.
    hidden_dim : int, default=14
        Number of hidden units in the LSTM layer.
    lr : float, default=0.015
        Base learning rate for Adam.
    clip_norm : float, default=5.0
        Global L2 gradient norm clipping threshold.
    seed : int, default=42
        Random seed for deterministic Xavier/Glorot initialization.
    """

    GATES = ("i", "f", "g", "o")

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 14,
        lr: float = 0.015,
        clip_norm: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.concat_dim = hidden_dim + input_dim
        self.lr = lr
        self.clip_norm = clip_norm
        self.rng = random.Random(seed)

        # Xavier initialization for gate weights W_k: [hidden_dim][concat_dim]
        scale = math.sqrt(2.0 / (self.concat_dim + hidden_dim))
        self.W: Dict[str, List[List[float]]] = {}
        self.b: Dict[str, List[float]] = {}
        for gate in self.GATES:
            self.W[gate] = [
                [self.rng.gauss(0.0, scale) for _ in range(self.concat_dim)]
                for _ in range(hidden_dim)
            ]
            # Initialize forget gate bias to +1.0 to encourage memory retention
            bias_val = 1.0 if gate == "f" else 0.0
            self.b[gate] = [bias_val for _ in range(hidden_dim)]

        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.W_y: List[float] = [self.rng.gauss(0.0, out_scale) for _ in range(hidden_dim)]
        self.b_y: float = 0.0

        self.reset_optimizer()

    def reset_optimizer(self) -> None:
        """Reset Adam first and second moment buffers (used on concept drift)."""
        self._adam_t = 0
        self._m_W: Dict[str, List[List[float]]] = {
            g: [[0.0] * self.concat_dim for _ in range(self.hidden_dim)]
            for g in self.GATES
        }
        self._v_W: Dict[str, List[List[float]]] = {
            g: [[0.0] * self.concat_dim for _ in range(self.hidden_dim)]
            for g in self.GATES
        }
        self._m_b: Dict[str, List[float]] = {
            g: [0.0] * self.hidden_dim for g in self.GATES
        }
        self._v_b: Dict[str, List[float]] = {
            g: [0.0] * self.hidden_dim for g in self.GATES
        }
        self._m_Wy: List[float] = [0.0] * self.hidden_dim
        self._v_Wy: List[float] = [0.0] * self.hidden_dim
        self._m_by: float = 0.0
        self._v_by: float = 0.0

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def _forward_with_cache(
        self, seq: Sequence[Sequence[float]]
    ) -> Tuple[float, List[Dict[str, List[float]]]]:
        """Run LSTM forward pass across `seq` and store activations for BPTT."""
        H = self.hidden_dim
        h = [0.0] * H
        c = [0.0] * H
        caches: List[Dict[str, List[float]]] = []

        for x_t in seq:
            z = h + list(x_t)  # [h_{t-1}; x_t]
            i_g = [0.0] * H
            f_g = [0.0] * H
            g_g = [0.0] * H
            o_g = [0.0] * H
            c_next = [0.0] * H
            tanh_c = [0.0] * H
            h_next = [0.0] * H

            Wi, Wf, Wg, Wo = self.W["i"], self.W["f"], self.W["g"], self.W["o"]
            bi, bf, bg, bo = self.b["i"], self.b["f"], self.b["g"], self.b["o"]
            D = self.concat_dim

            for j in range(H):
                wi_j, wf_j, wg_j, wo_j = Wi[j], Wf[j], Wg[j], Wo[j]
                si, sf, sg, so = bi[j], bf[j], bg[j], bo[j]
                for k in range(D):
                    zk = z[k]
                    si += wi_j[k] * zk
                    sf += wf_j[k] * zk
                    sg += wg_j[k] * zk
                    so += wo_j[k] * zk

                iv = _sigmoid(si)
                fv = _sigmoid(sf)
                gv = _tanh(sg)
                ov = _sigmoid(so)
                cn = fv * c[j] + iv * gv
                tc = _tanh(cn)
                hn = ov * tc

                i_g[j] = iv
                f_g[j] = fv
                g_g[j] = gv
                o_g[j] = ov
                c_next[j] = cn
                tanh_c[j] = tc
                h_next[j] = hn

            caches.append(
                {
                    "z": z,
                    "c_prev": c,
                    "i": i_g,
                    "f": f_g,
                    "g": g_g,
                    "o": o_g,
                    "tanh_c": tanh_c,
                }
            )
            h = h_next
            c = c_next

        y_hat = self.b_y
        for j in range(H):
            y_hat += self.W_y[j] * h[j]

        caches.append({"h_last": h})
        return y_hat, caches

    def predict(self, seq: Sequence[Sequence[float]]) -> float:
        """Predict scalar target for input sequence `[seq_len, input_dim]`."""
        y_hat, _ = self._forward_with_cache(seq)
        return y_hat

    def compute_gradients(
        self, seq: Sequence[Sequence[float]], target: float
    ) -> Tuple[
        float,
        Dict[str, List[List[float]]],
        Dict[str, List[float]],
        List[float],
        float,
    ]:
        """Compute loss and exact BPTT gradients for one `(seq, target)` sample."""
        y_hat, caches = self._forward_with_cache(seq)
        err = y_hat - target
        loss = 0.5 * err * err

        H = self.hidden_dim
        D = self.concat_dim
        h_last = caches[-1]["h_last"]

        dW: Dict[str, List[List[float]]] = {
            g: [[0.0] * D for _ in range(H)] for g in self.GATES
        }
        db: Dict[str, List[float]] = {g: [0.0] * H for g in self.GATES}
        dW_y = [err * h_last[j] for j in range(H)]
        db_y = err

        dh_next = [err * self.W_y[j] for j in range(H)]
        dc_next = [0.0] * H

        Wi, Wf, Wg, Wo = self.W["i"], self.W["f"], self.W["g"], self.W["o"]
        dWi, dWf, dWg, dWo = dW["i"], dW["f"], dW["g"], dW["o"]
        dbi, dbf, dbg, dbo = db["i"], db["f"], db["g"], db["o"]

        for t in range(len(seq) - 1, -1, -1):
            cache = caches[t]
            z = cache["z"]
            c_prev = cache["c_prev"]
            i_g = cache["i"]
            f_g = cache["f"]
            g_g = cache["g"]
            o_g = cache["o"]
            tanh_c = cache["tanh_c"]

            dz = [0.0] * D
            dc_prev = [0.0] * H

            for j in range(H):
                dh = dh_next[j]
                tc = tanh_c[j]
                ov = o_g[j]
                iv = i_g[j]
                fv = f_g[j]
                gv = g_g[j]

                do = dh * tc
                dc = dh * ov * (1.0 - tc * tc) + dc_next[j]
                df = dc * c_prev[j]
                di = dc * gv
                dg = dc * iv

                dai = di * iv * (1.0 - iv)
                daf = df * fv * (1.0 - fv)
                dag = dg * (1.0 - gv * gv)
                dao = do * ov * (1.0 - ov)

                dbi[j] += dai
                dbf[j] += daf
                dbg[j] += dag
                dbo[j] += dao

                wi_j, wf_j, wg_j, wo_j = Wi[j], Wf[j], Wg[j], Wo[j]
                dwi_j, dwf_j, dwg_j, dwo_j = dWi[j], dWf[j], dWg[j], dWo[j]

                for k in range(D):
                    zk = z[k]
                    dwi_j[k] += dai * zk
                    dwf_j[k] += daf * zk
                    dwg_j[k] += dag * zk
                    dwo_j[k] += dao * zk
                    dz[k] += (
                        wi_j[k] * dai
                        + wf_j[k] * daf
                        + wg_j[k] * dag
                        + wo_j[k] * dao
                    )

                dc_prev[j] = dc * fv

            dh_next = dz[:H]
            dc_next = dc_prev

        return loss, dW, db, dW_y, db_y

    def _apply_adam(
        self,
        dW: Dict[str, List[List[float]]],
        db: Dict[str, List[float]],
        dW_y: List[float],
        db_y: float,
        lr: float,
    ) -> None:
        """Clip global gradient norm and step Adam parameters."""
        sq_norm = db_y * db_y + sum(v * v for v in dW_y)
        for g in self.GATES:
            for val in db[g]:
                sq_norm += val * val
            for row in dW[g]:
                for val in row:
                    sq_norm += val * val

        norm = math.sqrt(sq_norm)
        scale = min(1.0, self.clip_norm / (norm + 1e-8))

        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1 ** self._adam_t)
        bc2 = 1.0 - (b2 ** self._adam_t)
        step_lr = lr * math.sqrt(bc2) / bc1

        for g in self.GATES:
            W_g = self.W[g]
            mW_g = self._m_W[g]
            vW_g = self._v_W[g]
            dW_g = dW[g]
            b_g = self.b[g]
            mb_g = self._m_b[g]
            vb_g = self._v_b[g]
            db_g = db[g]

            for j in range(self.hidden_dim):
                grad_b = db_g[j] * scale
                mb_g[j] = b1 * mb_g[j] + (1.0 - b1) * grad_b
                vb_g[j] = b2 * vb_g[j] + (1.0 - b2) * grad_b * grad_b
                b_g[j] -= step_lr * mb_g[j] / (math.sqrt(vb_g[j]) + eps)

                Wj, mWj, vWj, dWj = W_g[j], mW_g[j], vW_g[j], dW_g[j]
                for k in range(self.concat_dim):
                    grad = dWj[k] * scale
                    mWj[k] = b1 * mWj[k] + (1.0 - b1) * grad
                    vWj[k] = b2 * vWj[k] + (1.0 - b2) * grad * grad
                    Wj[k] -= step_lr * mWj[k] / (math.sqrt(vWj[k]) + eps)

        for j in range(self.hidden_dim):
            grad = dW_y[j] * scale
            self._m_Wy[j] = b1 * self._m_Wy[j] + (1.0 - b1) * grad
            self._v_Wy[j] = b2 * self._v_Wy[j] + (1.0 - b2) * grad * grad
            self.W_y[j] -= step_lr * self._m_Wy[j] / (math.sqrt(self._v_Wy[j]) + eps)

        grad_by = db_y * scale
        self._m_by = b1 * self._m_by + (1.0 - b1) * grad_by
        self._v_by = b2 * self._v_by + (1.0 - b2) * grad_by * grad_by
        self.b_y -= step_lr * self._m_by / (math.sqrt(self._v_by) + eps)

    def train_step(
        self, seq: Sequence[Sequence[float]], target: float, lr: float | None = None
    ) -> float:
        """Run one online BPTT + Adam update and return scalar loss."""
        loss, dW, db, dW_y, db_y = self.compute_gradients(seq, target)
        self._apply_adam(dW, db, dW_y, db_y, lr if lr is not None else self.lr)
        return loss

    def train_batch(
        self,
        samples: Sequence[Tuple[Sequence[Sequence[float]], float]],
        epochs: int = 1,
        lr: float | None = None,
    ) -> float:
        """Perform mini-batch replay updates over recent post-drift samples."""
        if not samples:
            return 0.0
        use_lr = lr if lr is not None else self.lr
        H = self.hidden_dim
        D = self.concat_dim
        n = len(samples)
        last_loss = 0.0

        for _ in range(epochs):
            acc_dW = {g: [[0.0] * D for _ in range(H)] for g in self.GATES}
            acc_db = {g: [0.0] * H for g in self.GATES}
            acc_dWy = [0.0] * H
            acc_dby = 0.0
            total_loss = 0.0

            for seq, target in samples:
                loss, dW, db, dW_y, db_y = self.compute_gradients(seq, target)
                total_loss += loss
                acc_dby += db_y
                for j in range(H):
                    acc_dWy[j] += dW_y[j]
                for g in self.GATES:
                    for j in range(H):
                        acc_db[g][j] += db[g][j]
                        for k in range(D):
                            acc_dW[g][j][k] += dW[g][j][k]

            inv_n = 1.0 / n
            acc_dby *= inv_n
            for j in range(H):
                acc_dWy[j] *= inv_n
            for g in self.GATES:
                for j in range(H):
                    acc_db[g][j] *= inv_n
                    for k in range(D):
                        acc_dW[g][j][k] *= inv_n

            self._apply_adam(acc_dW, acc_db, acc_dWy, acc_dby, use_lr)
            last_loss = total_loss * inv_n

        return last_loss
