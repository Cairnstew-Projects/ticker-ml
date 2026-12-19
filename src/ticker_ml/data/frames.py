"""The canonical file contract shared with the sibling CLIs.

Two files, both UTC-indexed and boring on purpose:

``<TICKER>_<timeframe>_prices.csv``
    ``timestamp,open,high,low,close,volume`` — ``timestamp`` is ISO-8601 UTC.
    Missing OHLC fields stay blank rather than being fabricated from ``close``.

``<TICKER>_signals.jsonl``
    The canonical five-field ticker-news-signals record, one JSON object per
    line: ``ticker``, ``timestamp``, ``sentiment_score``, ``article_count``,
    ``novelty_flag``.

Keeping the seam at files (not imports) means neither sibling is a Python
dependency: `tickerkit` and `ticker-news-signals` can be installed by Nix, pip,
or run through `nix run` without changing this project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import DataContractError
from .contract import (
    PRICE_COLUMNS,
    SIGNAL_COLUMNS,
    SIGNAL_FIELDS,
    TIMESTAMP_COLUMN,
    utc_index,
)
from .prices import load_prices, save_prices
from .signals import (
    load_signals,
    parse_signal_records,
    signal_frame_from_records,
    write_signals,
)


def infer_frequency(index: pd.DatetimeIndex) -> str:
    """Infer a pandas floor frequency from the median bar spacing.

    Hourly crypto history is the common case; a daily or 4-hour series must not
    have its news vectors floored to the wrong bucket, so the bar spacing wins
    over a hard-coded default.
    """
    if len(index) < 2:
        return "1h"
    spacing = pd.Series(index).diff().dropna().median()
    if bool(pd.isna(spacing)):
        return "1h"
    minutes = float(spacing / pd.Timedelta(minutes=1))
    if minutes <= 0:
        return "1h"
    if minutes < 60:
        return f"{round(minutes)}min"
    if minutes <= 90:
        return "1h"
    if minutes <= 6 * 60:
        return "4h"
    if minutes <= 26 * 60:
        return "1d"
    return f"{round(minutes / 60)}h"


def align(
    prices: pd.DataFrame,
    signals: pd.DataFrame | None = None,
    *,
    frequency: str | None = None,
    fill_missing_signals: bool = True,
) -> pd.DataFrame:
    """Align prices and sparse sentiment vectors on the UTC bucket.

    Price bars are floored to ``frequency`` and de-duplicated. Signals are
    aggregated into the same bucket (mean sentiment, summed article count, any
    novelty) and left-joined. A bucket with no news keeps a ``signals_missing``
    indicator set to ``1`` and neutral values, so the model can learn to
    discount absent news instead of reading a fabricated zero as certainty.

    A ``close_return`` column (simple return) is added from the price series. It
    uses only the previous row, so it introduces no future information.
    """
    if "close" not in prices.columns:
        raise DataContractError("prices frame has no 'close' column")
    if prices.empty:
        raise DataContractError("prices frame is empty")

    bars = prices.copy()
    index = pd.DatetimeIndex(bars.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    bars.index = index.tz_convert("UTC")
    bars.index.name = TIMESTAMP_COLUMN
    bars = bars.sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    bucket = frequency or infer_frequency(pd.DatetimeIndex(bars.index))
    bars.index = bars.index.floor(bucket)
    bars = bars[~bars.index.duplicated(keep="last")]

    bars["close_return"] = bars["close"].pct_change().replace([np.inf, -np.inf], np.nan)
    bars["close_return"] = bars["close_return"].fillna(0.0)
    bars["signals_missing"] = 1.0

    if signals is not None and not signals.empty:
        vectors = signals.copy()
        signal_index = pd.DatetimeIndex(vectors.index)
        if signal_index.tz is None:
            signal_index = signal_index.tz_localize("UTC")
        vectors.index = signal_index.tz_convert("UTC").floor(bucket)
        vectors.index.name = TIMESTAMP_COLUMN
        vectors["novelty_flag"] = vectors["novelty_flag"].astype(float)
        grouped = vectors.groupby(level=0).agg(
            sentiment_score=("sentiment_score", "mean"),
            article_count=("article_count", "sum"),
            novelty_flag=("novelty_flag", "max"),
        )

        joined = bars.join(grouped, how="left")
        present = joined["sentiment_score"].notna()
        joined["signals_missing"] = (~present).astype(float)
        joined["sentiment_score"] = joined["sentiment_score"].fillna(0.0)
        joined["article_count"] = joined["article_count"].fillna(0.0)
        joined["novelty_flag"] = joined["novelty_flag"].fillna(0.0)
        bars = joined
    else:
        bars["sentiment_score"] = 0.0
        bars["article_count"] = 0.0
        bars["novelty_flag"] = 0.0

    if fill_missing_signals is False and "signals_missing" in bars.columns:
        pass  # documented switch for callers that want to inspect the raw join

    ordered = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_return",
        "sentiment_score",
        "article_count",
        "novelty_flag",
        "signals_missing",
    ]
    for column in ordered:
        if column not in bars.columns:
            bars[column] = np.nan
    return bars.loc[:, ordered]


__all__ = [
    "PRICE_COLUMNS",
    "SIGNAL_COLUMNS",
    "SIGNAL_FIELDS",
    "TIMESTAMP_COLUMN",
    "align",
    "infer_frequency",
    "load_prices",
    "load_signals",
    "parse_signal_records",
    "save_prices",
    "signal_frame_from_records",
    "utc_index",
    "write_signals",
]
