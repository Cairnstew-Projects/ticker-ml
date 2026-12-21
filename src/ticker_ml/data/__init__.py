"""Canonical data loading, alignment, and sliding-window construction."""

from __future__ import annotations

from .frames import align, load_prices, load_signals, save_prices, write_signals
from .scale import Normalizer
from .targets import predictions_to_price, target_values
from .windows import Split, WindowedData, WindowSpec, build_windows

__all__ = [
    "Normalizer",
    "Split",
    "WindowSpec",
    "WindowedData",
    "align",
    "build_windows",
    "load_prices",
    "load_signals",
    "predictions_to_price",
    "save_prices",
    "target_values",
    "write_signals",
]
