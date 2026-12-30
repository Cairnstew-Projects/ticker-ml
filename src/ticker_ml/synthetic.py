"""A deterministic synthetic series for the Week 9 offline lab.

The generator mirrors the lecture's artificial series: a sine wave with an
upward trend and Gaussian noise, normalised to mean 0 / standard deviation 1.
It exists so the full pipeline — windows, three architectures, metrics — can be
exercised with no network and no fetched data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class SyntheticSpec:
    """Shape of the artificial series.

    ``amplitude`` and ``period`` split the lecture's single ``seasonality``
    parameter into the two things it actually controls, so a longer wave is a
    deliberate choice rather than a side effect.
    """

    length: int = 4000
    trend: float = 0.1
    amplitude: float = 50.0
    period: float = 50.0
    noise: float = 3.0
    seed: int = 42
    start: str = "2024-01-01T00:00:00Z"
    frequency: str = "1h"

    def __post_init__(self) -> None:
        if self.length < 10:
            raise ValueError("length must be at least 10")
        numeric = (self.trend, self.amplitude, self.period, self.noise)
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("trend, amplitude, period, and noise must be finite numbers")
        if self.period <= 0:
            raise ValueError("period must be positive")
        if self.noise < 0:
            raise ValueError("noise must be non-negative")


def make_series(spec: SyntheticSpec | None = None) -> pd.DataFrame:
    """Return a timestamp-indexed frame with one ``value`` column."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    steps = np.arange(spec.length, dtype=np.float64)

    season = spec.amplitude * np.sin(steps / spec.period)
    trend = spec.trend * steps
    noise = spec.noise * rng.standard_normal(spec.length)
    values = season + trend + noise

    std = float(values.std())
    if std == 0:
        raise ValueError("generated series is constant; adjust the spec")
    values = (values - float(values.mean())) / std

    start = pd.Timestamp(spec.start)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    index = pd.date_range(start=start, periods=spec.length, freq=spec.frequency)
    index.name = "timestamp"
    return pd.DataFrame({"value": values}, index=index)
