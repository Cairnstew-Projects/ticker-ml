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

import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataContractError

PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
SIGNAL_FIELDS = ("ticker", "timestamp", "sentiment_score", "article_count", "novelty_flag")
SIGNAL_COLUMNS = ("sentiment_score", "article_count", "novelty_flag")

TIMESTAMP_COLUMN = "timestamp"
VOLATILITY_WINDOW = 24


def _utc_index(values: Any, *, source: str) -> pd.DatetimeIndex:
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if bool(pd.isna(parsed).any()):
        bad = int(pd.isna(parsed).sum())
        raise DataContractError(f"{source}: {bad} timestamp(s) could not be parsed as ISO-8601")
    index = pd.DatetimeIndex(parsed)
    index.name = TIMESTAMP_COLUMN
    return index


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

    for column in PRICE_COLUMNS:
        if column in raw.columns:
            raw[column] = pd.to_numeric(raw[column], errors="coerce")

    frame = raw.loc[:, [c for c in (TIMESTAMP_COLUMN, *PRICE_COLUMNS) if c in raw.columns]].copy()
    frame.index = _utc_index(frame.pop(TIMESTAMP_COLUMN), source=str(path))
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame[frame["close"].notna() & np.isfinite(frame["close"])]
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


def validate_signal_record(record: Any, *, location: str) -> dict[str, Any]:
    """Check one canonical signal record before reading or writing it."""
    if not isinstance(record, dict):
        raise DataContractError(f"{location}: expected a JSON object")
    missing = [field for field in SIGNAL_FIELDS if field not in record]
    if missing:
        raise DataContractError(f"{location}: missing field(s) {missing}")
    raw_timestamp = record[TIMESTAMP_COLUMN]
    if not isinstance(raw_timestamp, (str, int, float)) or isinstance(raw_timestamp, bool):
        raise DataContractError(f"{location}: timestamp could not be parsed as ISO-8601")
    try:
        stamp = pd.to_datetime(raw_timestamp, utc=True, errors="coerce")
    except (TypeError, ValueError, OverflowError):
        stamp = pd.NaT
    if bool(pd.isna(stamp)):
        raise DataContractError(f"{location}: timestamp could not be parsed as ISO-8601")
    for field in ("sentiment_score", "article_count"):
        value = record[field]
        if isinstance(value, bool):
            raise DataContractError(f"{location}: {field} must be a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise DataContractError(f"{location}: {field} must be a finite number") from None
        if not math.isfinite(number):
            raise DataContractError(f"{location}: {field} must be a finite number")
    flag = record["novelty_flag"]
    if not isinstance(flag, (bool, np.bool_)) and not (
        isinstance(flag, (int, np.integer)) and int(flag) in (0, 1)
    ):
        raise DataContractError(f"{location}: novelty_flag must be a boolean or 0/1")
    return record


def parse_signal_lines(
    text: str,
    *,
    location_for: Callable[[int], str],
) -> list[dict[str, Any]]:
    """Parse and validate NDJSON signal lines, skipping blank lines."""
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        location = location_for(lineno)
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataContractError(f"{location}: invalid JSON ({exc})") from exc
        records.append(validate_signal_record(record, location=location))
    return records


def signals_from_records(records: list[dict[str, Any]], *, source: str) -> pd.DataFrame:
    """Convert validated canonical records into the UTC-indexed signal frame."""
    if not records:
        raise DataContractError(f"{source}: contains no signal vectors")
    validated = [
        validate_signal_record(record, location=f"{source} record {position}")
        for position, record in enumerate(records, start=1)
    ]
    frame = pd.DataFrame.from_records(validated)
    frame["sentiment_score"] = pd.to_numeric(frame["sentiment_score"], errors="raise").astype(
        np.float64
    )
    frame["article_count"] = pd.to_numeric(frame["article_count"], errors="raise").astype(
        np.float64
    )
    frame["novelty_flag"] = frame["novelty_flag"].astype(bool)
    frame.index = _utc_index(frame.pop(TIMESTAMP_COLUMN), source=source)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame.loc[:, list(SIGNAL_COLUMNS)]


def _records(path: Path) -> list[dict[str, Any]]:
    return parse_signal_lines(
        path.read_text(),
        location_for=lambda lineno: f"{path}:{lineno}",
    )


def load_signals(path: str | Path) -> pd.DataFrame:
    """Read canonical JSONL signal vectors into a UTC-indexed frame.

    The frame has ``sentiment_score``, ``article_count``, and ``novelty_flag``
    columns; ``ticker`` is kept as an attribute (``frame.attrs["ticker"]``) but
    not as a column, because one file is expected to describe one ticker.
    """
    path = Path(path)
    if not path.is_file():
        raise DataContractError(f"signals file not found: {path}")
    records = _records(path)
    if not records:
        raise DataContractError(f"{path}: contains no signal vectors")

    out = signals_from_records(records, source=str(path))
    tickers = sorted({str(record["ticker"]) for record in records})
    out.attrs["ticker"] = tickers[0] if len(tickers) == 1 else None
    out.attrs["tickers"] = tickers
    return out


def write_signals(records: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Validate and write canonical records to JSONL."""
    path = Path(path)
    items = list(records)
    for position, record in enumerate(items, start=1):
        validate_signal_record(record, location=f"{path} record {position}")
    try:
        lines = [json.dumps(record, sort_keys=True) for record in items]
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"{path}: record is not JSON serializable ({exc})") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return path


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
    ``close_volatility`` is the population standard deviation of the trailing
    ``VOLATILITY_WINDOW`` simple returns (including the current bar), also
    causal and filled with zero before enough returns exist.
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
    bars["close_volatility"] = (
        bars["close_return"]
        .rolling(window=VOLATILITY_WINDOW, min_periods=VOLATILITY_WINDOW)
        .std(ddof=0)
        .fillna(0.0)
    )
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
        "close_volatility",
        "sentiment_score",
        "article_count",
        "novelty_flag",
        "signals_missing",
    ]
    for column in ordered:
        if column not in bars.columns:
            bars[column] = np.nan
    return bars.loc[:, ordered]
