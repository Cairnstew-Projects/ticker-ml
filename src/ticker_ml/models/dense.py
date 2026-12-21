"""Fully connected baseline: flattens the window and ignores its order."""

from __future__ import annotations

from torch import Tensor, nn

from .base import Forecaster, as_batch


class DenseForecaster(Forecaster):
    """The lecture's weakest model — a dense stack over a flattened window."""

    def __init__(
        self, *, window: int, features: int, hidden: int = 64, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if window < 1 or features < 1 or hidden < 1:
            raise ValueError("window, features, and hidden must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.window = window
        self.features = features
        # Keep the legacy module indices (net.1 / net.3) so pre-dropout
        # checkpoints still load without key remapping.
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window * features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch = as_batch(x)
        hidden = self.net[:3](batch)
        return self.net[3](self.drop(hidden)).squeeze(-1)
