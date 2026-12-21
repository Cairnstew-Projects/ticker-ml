"""The three Week 9 architectures, one module each."""

from __future__ import annotations

from .base import Forecaster, parameter_count
from .cnn import CNNForecaster
from .dense import DenseForecaster
from .lstm import LSTMForecaster

MODEL_NAMES = ("dense", "cnn", "lstm")


def build_model(
    name: str,
    *,
    window: int,
    features: int,
    hidden: int = 64,
    filters: int = 32,
    kernel: int = 7,
    dropout: float = 0.0,
) -> Forecaster:
    """Construct a forecaster from its registry name."""
    if name == "dense":
        return DenseForecaster(window=window, features=features, hidden=hidden, dropout=dropout)
    if name == "cnn":
        return CNNForecaster(
            window=window,
            features=features,
            filters=filters,
            kernel=kernel,
            dropout=dropout,
        )
    if name == "lstm":
        return LSTMForecaster(features=features, hidden=hidden, dropout=dropout)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


__all__ = [
    "MODEL_NAMES",
    "CNNForecaster",
    "DenseForecaster",
    "Forecaster",
    "LSTMForecaster",
    "build_model",
    "parameter_count",
]
