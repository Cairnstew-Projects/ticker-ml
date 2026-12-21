"""1-D convolutional forecaster: a kernel slides over time steps."""

from __future__ import annotations

from torch import Tensor, nn

from .base import Forecaster, as_batch


class CNNForecaster(Forecaster):
    """A Conv1d layer over the window, then a linear head.

    ``padding="same"`` keeps the output length equal to the input window for any
    positive kernel, so an even kernel (e.g. 4) cannot silently shorten it.
    """

    def __init__(
        self,
        *,
        window: int,
        features: int,
        filters: int = 32,
        kernel: int = 7,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if window < 1 or features < 1 or filters < 1 or kernel < 1:
            raise ValueError("window, features, filters, and kernel must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.window = window
        self.features = features
        self.conv = nn.Conv1d(features, filters, kernel_size=kernel, padding="same")
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(filters * window, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch = as_batch(x)
        # (batch, window, features) -> (batch, features, window)
        convolved = self.conv(batch.transpose(1, 2))
        return self.head(self.drop(convolved)).squeeze(-1)
