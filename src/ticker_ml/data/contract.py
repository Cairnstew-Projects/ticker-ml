"""Shared canonical-file constants and timestamp validation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..errors import DataContractError

PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
SIGNAL_FIELDS = ("ticker", "timestamp", "sentiment_score", "article_count", "novelty_flag")
SIGNAL_COLUMNS = ("sentiment_score", "article_count", "novelty_flag")

TIMESTAMP_COLUMN = "timestamp"


def utc_index(values: Any, *, source: str) -> pd.DatetimeIndex:
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if bool(pd.isna(parsed).any()):
        bad = int(pd.isna(parsed).sum())
        raise DataContractError(f"{source}: {bad} timestamp(s) could not be parsed as ISO-8601")
    index = pd.DatetimeIndex(parsed)
    index.name = TIMESTAMP_COLUMN
    return index


__all__ = [
    "PRICE_COLUMNS",
    "SIGNAL_COLUMNS",
    "SIGNAL_FIELDS",
    "TIMESTAMP_COLUMN",
    "utc_index",
]
