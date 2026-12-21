"""Optional PyTorch LSTM backend with the same interface as PurePythonLSTM.

Use `--backend torch` when PyTorch is installed in your environment.
"""

from __future__ import annotations

from typing import Sequence, Tuple


class TorchLSTMWrapper:
    """Wrapper around `torch.nn.LSTM` for online sequence regression."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 14,
        lr: float = 0.015,
        clip_norm: float = 5.0,
        seed: int = 42,
    ) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError(
                "PyTorch is not installed. Run `pip install torch` or use `--backend pure`."
            ) from exc

        self.torch = torch
        self.nn = nn
        torch.manual_seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.clip_norm = clip_norm

        class _Net(nn.Module):
            def __init__(self, in_d: int, hid_d: int) -> None:
                super().__init__()
                self.lstm = nn.LSTM(in_d, hid_d, batch_first=True)
                self.head = nn.Linear(hid_d, 1)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :]).squeeze(-1)

        self.model = _Net(input_dim, hidden_dim)
        self.loss_fn = nn.MSELoss()
        self.reset_optimizer()

    def reset_optimizer(self) -> None:
        self.optimizer = self.torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def predict(self, seq: Sequence[Sequence[float]]) -> float:
        self.model.eval()
        with self.torch.no_grad():
            x = self.torch.tensor([seq], dtype=self.torch.float32)
            return float(self.model(x).item())

    def train_step(
        self, seq: Sequence[Sequence[float]], target: float, lr: float | None = None
    ) -> float:
        if lr is not None:
            self.set_lr(lr)
        self.model.train()
        x = self.torch.tensor([seq], dtype=self.torch.float32)
        y = self.torch.tensor([target], dtype=self.torch.float32)

        self.optimizer.zero_grad()
        pred = self.model(x)
        loss = 0.5 * self.loss_fn(pred, y)
        loss.backward()
        self.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
        self.optimizer.step()
        return float(loss.item())

    def train_batch(
        self,
        samples: Sequence[Tuple[Sequence[Sequence[float]], float]],
        epochs: int = 1,
        lr: float | None = None,
    ) -> float:
        if not samples:
            return 0.0
        if lr is not None:
            self.set_lr(lr)
        self.model.train()
        x = self.torch.tensor([s[0] for s in samples], dtype=self.torch.float32)
        y = self.torch.tensor([s[1] for s in samples], dtype=self.torch.float32)

        last_loss = 0.0
        for _ in range(epochs):
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = 0.5 * self.loss_fn(pred, y)
            loss.backward()
            self.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
            self.optimizer.step()
            last_loss = float(loss.item())
        return last_loss
