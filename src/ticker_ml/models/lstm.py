"""LSTM forecaster: the whole sequence in, the last hidden state out."""

from __future__ import annotations

from torch import Tensor, nn

from .base import Forecaster, as_batch


class LSTMForecaster(Forecaster):
    """The lecture's most powerful, slowest model — one LSTM layer."""

    def __init__(self, *, features: int, hidden: int = 64, layers: int = 1) -> None:
        super().__init__()
        if features < 1 or hidden < 1 or layers < 1:
            raise ValueError("features, hidden, and layers must be positive")
        self.features = features
        self.hidden = hidden
        self.lstm = nn.LSTM(
            input_size=features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: Tensor) -> Tensor:
        batch = as_batch(x)
        output, _ = self.lstm(batch)
        return self.head(output[:, -1, :]).squeeze(-1)
