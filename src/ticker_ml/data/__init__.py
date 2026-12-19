"""Canonical data loading, alignment, and sliding-window construction."""

from __future__ import annotations

from .frames import (
    align,
    load_prices,
    load_signals,
    parse_signal_records,
    save_prices,
    signal_frame_from_records,
    write_signals,
)
from .scale import Normalizer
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
    "parse_signal_records",
    "save_prices",
    "signal_frame_from_records",
    "write_signals",
]
