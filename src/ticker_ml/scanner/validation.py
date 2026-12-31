"""Shared bounds validation for scanner specs and profiles."""

from __future__ import annotations

import math
from typing import cast

import pandas as pd


def finite_or_none(value: float) -> float | None:
    """Return a JSON-safe float, or ``None`` for NaN/inf."""
    return float(value) if math.isfinite(value) else None


def validate_scan_bounds(
    *,
    lookback: int,
    min_bars: int,
    reference_bars: int,
    windows: int,
    min_dollar_volume: float | None,
    max_stale: pd.Timedelta | str | None,
    shortlist: int | None,
    max_correlation: float | None,
    min_news_coverage: float | None = None,
    prefix: str = "",
) -> pd.Timedelta | None:
    """Validate the knobs shared by ``ScanSpec`` and ``ScanProfile``."""
    if lookback < 2:
        raise ValueError(f"{prefix}lookback must be at least 2")
    if min_bars < lookback:
        raise ValueError(f"{prefix}min_bars must be at least lookback")
    if reference_bars < min_bars:
        raise ValueError(f"{prefix}reference_bars must be at least min_bars")
    if windows < 1:
        raise ValueError(f"{prefix}windows must be at least 1")
    if min_dollar_volume is not None:
        if not math.isfinite(min_dollar_volume):
            raise ValueError(f"{prefix}min_dollar_volume must be finite")
        if min_dollar_volume < 0:
            raise ValueError(f"{prefix}min_dollar_volume must be non-negative")
    parsed_stale: pd.Timedelta | None = None
    if max_stale is not None:
        try:
            parsed_stale = cast(pd.Timedelta, pd.Timedelta(max_stale))
        except ValueError as exc:
            raise ValueError(f"{prefix}max_stale is not a valid duration: {max_stale!r}") from exc
        if not parsed_stale > pd.Timedelta(0):
            raise ValueError(f"{prefix}max_stale must be a positive duration")
    if shortlist is not None and shortlist < 1:
        raise ValueError(f"{prefix}shortlist must be at least 1")
    if max_correlation is not None and not 0.0 <= max_correlation <= 1.0:
        raise ValueError(f"{prefix}max_correlation must be between 0 and 1")
    if min_news_coverage is not None:
        if not math.isfinite(min_news_coverage):
            raise ValueError(f"{prefix}min_news_coverage must be finite")
        if not 0.0 <= min_news_coverage <= 1.0:
            raise ValueError(f"{prefix}min_news_coverage must be between 0 and 1")
    return parsed_stale
