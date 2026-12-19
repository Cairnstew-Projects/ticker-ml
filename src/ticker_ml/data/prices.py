"""Canonical prices CSV loader and writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import DataContractError
from .contract import PRICE_COLUMNS, TIMESTAMP_COLUMN, utc_index


def load_prices(path: str | Path) -> pd.DataFrame:
    """Read a canonical prices CSV into a UTC-indexed frame.

    Rows without a usable ``close`` are dropped (a forecast target cannot be
    missing); optional OHLC/volume fields stay ``NaN`` where the source did not
    publish them. Duplicate timestamps keep the last row, matching the
    "re-pulling an hour is idempotent" contract of the producers.
    """
    path = Path(path)
    if not path.is_file():
        raise DataContractError(f"prices file not found: {path}")
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - pandas message varies
        raise DataContractError(f"{path}: not a readable CSV ({exc})") from exc

    if TIMESTAMP_COLUMN not in raw.columns or "close" not in raw.columns:
        raise DataContractError(
            f"{path}: expected at least 'timestamp' and 'close'; got columns {list(raw.columns)}"
        )

    for column in (*PRICE_COLUMNS,):
        if column in raw.columns:
            raw[column] = pd.to_numeric(raw[column], errors="coerce")

    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")
    frame = raw.loc[:, [c for c in (TIMESTAMP_COLUMN, *PRICE_COLUMNS) if c in raw.columns]].copy()
    frame.index = utc_index(frame.pop(TIMESTAMP_COLUMN), source=str(path))
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame[frame["close"].notna()]
    if frame.empty:
        raise DataContractError(f"{path}: no rows with a numeric close")
    for column in PRICE_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame.loc[:, list(PRICE_COLUMNS)]


def save_prices(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a UTC-indexed frame in the canonical CSV form."""
    if "close" not in frame.columns:
        raise DataContractError("prices frame has no 'close' column")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    index = pd.DatetimeIndex(out.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    out.index = index.tz_convert("UTC")
    out.index.name = TIMESTAMP_COLUMN
    columns = [c for c in PRICE_COLUMNS if c in out.columns]
    out.loc[:, columns].to_csv(path, date_format="%Y-%m-%dT%H:%M:%SZ")
    return path


__all__ = ["load_prices", "save_prices"]
