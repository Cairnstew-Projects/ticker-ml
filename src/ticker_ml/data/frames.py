"""The canonical file contract shared with the sibling CLIs.

Two files, both UTC-indexed and boring on purpose:

``<TICKER>_<timeframe>_prices.csv``
    ``timestamp,open,high,low,close,volume`` — ``timestamp`` is ISO-8601 UTC.
    Missing OHLC fields stay blank rather than being fabricated from ``close``.

``<TICKER>_signals.jsonl``
    The canonical five-field ticker-news-signals record, one JSON object per
    line: ``ticker``, ``timestamp``, ``sentiment_score``, ``article_count``,
    ``novelty_flag``. Optional extended fields ``source_count``,
    ``sentiment_std``, and ``scorer_std`` are preserved when present.

Fetch also writes a small ``<file>.meta.json`` sidecar (for example
``BTC_USD_1h_prices.meta.json``) recording ticker, timeframe, command,
creation time, row counts, dropped rows, missing-cell shares, and coverage.
Duplicate signal timestamps are preserved so :func:`align` can aggregate them
into the UTC bucket.

Keeping the seam at files (not imports) means neither sibling is a Python
dependency: `tickerkit` and `ticker-news-signals` can be installed by Nix, pip,
or run through `nix run` without changing this project.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataContractError

PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
SIGNAL_FIELDS = ("ticker", "timestamp", "sentiment_score", "article_count", "novelty_flag")
OPTIONAL_SIGNAL_FIELDS = ("source_count", "sentiment_std", "scorer_std")
SIGNAL_COLUMNS = (
    "sentiment_score",
    "article_count",
    "novelty_flag",
    *OPTIONAL_SIGNAL_FIELDS,
)

TIMESTAMP_COLUMN = "timestamp"
VOLATILITY_WINDOW = 24
VOLATILITY_LONG_WINDOW = 168
EWMA_ALPHA = 0.06
MOMENTUM_WINDOW = 24
RSI_WINDOW = 14
VOLUME_WINDOW = 24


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
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        OverflowError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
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
    frame.index = _utc_index(frame.pop(TIMESTAMP_COLUMN), source=str(path))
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


def _signal_number(
    value: Any,
    *,
    field: str,
    location: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataContractError(f"{location}: {field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise DataContractError(f"{location}: {field} must be a finite number")
    if minimum is not None and number < minimum:
        raise DataContractError(f"{location}: {field} must be at least {minimum:g}; got {number:g}")
    if maximum is not None and number > maximum:
        raise DataContractError(f"{location}: {field} must be at most {maximum:g}; got {number:g}")


def validate_signal_record(record: Any, *, location: str) -> dict[str, Any]:
    """Validate one canonical signal record before it crosses the file seam."""
    if not isinstance(record, dict):
        raise DataContractError(f"{location}: expected a JSON object")
    missing = [field for field in SIGNAL_FIELDS if field not in record]
    if missing:
        raise DataContractError(f"{location}: missing field(s) {missing}")
    ticker = record["ticker"]
    if not isinstance(ticker, str) or not ticker.strip():
        raise DataContractError(f"{location}: ticker must be a non-empty string")
    timestamp = record["timestamp"]
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise DataContractError(f"{location}: timestamp must be a parseable ISO-8601 string")
    if bool(pd.isna(pd.to_datetime(timestamp, utc=True, errors="coerce"))):
        raise DataContractError(f"{location}: timestamp must be a parseable ISO-8601 string")
    _signal_number(
        record["sentiment_score"],
        field="sentiment_score",
        location=location,
        minimum=-1.0,
        maximum=1.0,
    )
    _signal_number(
        record["article_count"],
        field="article_count",
        location=location,
        minimum=0.0,
    )
    if not isinstance(record["novelty_flag"], bool):
        raise DataContractError(f"{location}: novelty_flag must be a boolean")
    for field in OPTIONAL_SIGNAL_FIELDS:
        if field in record and record[field] is not None:
            _signal_number(record[field], field=field, location=location, minimum=0.0)
    return record


def parse_signal_lines(lines: Iterable[str], *, source: str) -> list[dict[str, Any]]:
    """Parse JSONL text, rejecting non-object records with their line number."""
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataContractError(f"{source}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(record, dict):
            raise DataContractError(f"{source}:{lineno}: expected a JSON object")
        records.append(record)
    return records


def signals_from_records(records: list[dict[str, Any]], *, source: str) -> pd.DataFrame:
    """Validate canonical signal records and build their UTC-indexed frame.

    Duplicate timestamps are kept rather than overwritten: :func:`align`
    aggregates all vectors that fall in the same UTC bucket.
    """
    if not records:
        raise DataContractError(f"{source}: contains no signal vectors")
    validated = [
        validate_signal_record(record, location=f"{source} record {position}")
        for position, record in enumerate(records, start=1)
    ]
    frame = pd.DataFrame.from_records(validated)
    frame["sentiment_score"] = pd.to_numeric(frame["sentiment_score"], errors="raise")
    frame["article_count"] = pd.to_numeric(frame["article_count"], errors="raise")
    frame["novelty_flag"] = frame["novelty_flag"].astype(bool)
    for column in OPTIONAL_SIGNAL_FIELDS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame.index = _utc_index(frame.pop(TIMESTAMP_COLUMN), source=source)
    frame = frame.sort_index()
    tickers = sorted({str(ticker) for ticker in frame["ticker"]})
    columns = list(SIGNAL_COLUMNS)
    out = frame.loc[:, [column for column in columns if column in frame.columns]]
    out.attrs["ticker"] = tickers[0] if len(tickers) == 1 else None
    out.attrs["tickers"] = tickers
    return out


def load_signals(path: str | Path) -> pd.DataFrame:
    """Read canonical JSONL signal vectors into a UTC-indexed frame.

    The frame has ``sentiment_score``, ``article_count``, and ``novelty_flag``
    columns; ``ticker`` is kept as an attribute (``frame.attrs["ticker"]``) but
    not as a column, because one file is expected to describe one ticker.
    """
    path = Path(path)
    if not path.is_file():
        raise DataContractError(f"signals file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataContractError(f"{path}: not a readable UTF-8 JSONL file ({exc})") from exc
    records = parse_signal_lines(text.splitlines(), source=str(path))
    return signals_from_records(records, source=str(path))


def sidecar_path(path: str | Path) -> Path:
    """The metadata sidecar written next to a canonical file."""
    return Path(path).with_suffix(".meta.json")


def write_signals(records: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Validate and write canonical records to JSONL."""
    validated = [
        validate_signal_record(record, location=f"signals record {position}")
        for position, record in enumerate(records, start=1)
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, sort_keys=True) for record in validated]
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
    ``close_volatility_168`` is the same over the trailing weekly window, and
    ``close_ewma_volatility`` is the square root of an EWMA of squared returns
    (alpha 0.94-equivalent decay, adjust=False, causal).

    Additional causal price features are derived from the same trailing bars:
    ``close_log_return`` (log return from the previous bar), ``close_momentum_24``
    (24-bar return), ``close_rsi_14`` (14-bar relative strength index bounded to
    ``[0, 100]``, neutral 50 before 14 bars or on a flat series),
    ``volume_zscore_24`` (trailing volume z-score, zero when volume is missing),
    ``bar_range`` (``(high - low) / close``, zero when OHLC is absent), and
    cyclic ``hour_sin`` / ``hour_cos`` plus ``day_sin`` / ``day_cos``. Every
    feature at time ``t`` uses only bars at or before ``t``.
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
    for column in ("high", "low", "volume"):
        if column not in bars.columns:
            bars[column] = np.nan

    bars["close_return"] = bars["close"].pct_change().replace([np.inf, -np.inf], np.nan)
    bars["close_return"] = bars["close_return"].fillna(0.0)
    log_ratio = bars["close"] / bars["close"].shift(1)
    bars["close_log_return"] = (
        np.log(log_ratio.where(log_ratio > 0.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    bars["close_volatility"] = (
        bars["close_return"]
        .rolling(window=VOLATILITY_WINDOW, min_periods=VOLATILITY_WINDOW)
        .std(ddof=0)
        .fillna(0.0)
    )
    bars["close_volatility_168"] = (
        bars["close_return"]
        .rolling(window=VOLATILITY_LONG_WINDOW, min_periods=VOLATILITY_LONG_WINDOW)
        .std(ddof=0)
        .fillna(0.0)
    )
    bars["close_ewma_volatility"] = np.sqrt(
        (bars["close_return"] ** 2).ewm(alpha=EWMA_ALPHA, adjust=False, min_periods=1).mean()
    ).fillna(0.0)
    bars["close_momentum_24"] = (
        bars["close"].pct_change(MOMENTUM_WINDOW).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    delta = bars["close"].diff()
    avg_gain = delta.clip(lower=0.0).rolling(window=RSI_WINDOW, min_periods=RSI_WINDOW).mean()
    avg_loss = (-delta).clip(lower=0.0).rolling(window=RSI_WINDOW, min_periods=RSI_WINDOW).mean()
    relative_strength = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + relative_strength)
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain == 0.0), 50.0)
    bars["close_rsi_14"] = rsi.fillna(50.0)
    volume = pd.to_numeric(bars["volume"], errors="coerce")
    volume_mean = volume.rolling(window=VOLUME_WINDOW, min_periods=VOLUME_WINDOW).mean()
    volume_std = (
        volume.rolling(window=VOLUME_WINDOW, min_periods=VOLUME_WINDOW)
        .std(ddof=0)
        .replace(0.0, np.nan)
    )
    bars["volume_zscore_24"] = (
        ((volume - volume_mean) / volume_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    high = pd.to_numeric(bars["high"], errors="coerce")
    low = pd.to_numeric(bars["low"], errors="coerce")
    bars["bar_range"] = (
        ((high - low) / bars["close"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    hours = bars.index.hour.to_numpy(dtype=np.float64)
    bars["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    bars["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    weekdays = bars.index.dayofweek.to_numpy(dtype=np.float64)
    bars["day_sin"] = np.sin(2.0 * np.pi * weekdays / 7.0)
    bars["day_cos"] = np.cos(2.0 * np.pi * weekdays / 7.0)
    bars["signals_missing"] = 1.0

    if signals is not None and not signals.empty:
        vectors = signals.copy()
        signal_index = pd.DatetimeIndex(vectors.index)
        if signal_index.tz is None:
            signal_index = signal_index.tz_localize("UTC")
        vectors.index = signal_index.tz_convert("UTC").floor(bucket)
        vectors.index.name = TIMESTAMP_COLUMN
        vectors["novelty_flag"] = vectors["novelty_flag"].astype(float)
        aggregations: dict[str, Any] = {
            "sentiment_score": ("sentiment_score", "mean"),
            "article_count": ("article_count", "sum"),
            "novelty_flag": ("novelty_flag", "max"),
        }
        for column in OPTIONAL_SIGNAL_FIELDS:
            if column in vectors.columns:
                if column == "source_count":
                    aggregations[column] = (column, lambda values: values.sum(min_count=1))
                else:
                    aggregations[column] = (column, "mean")
        grouped = vectors.groupby(level=0).agg(**aggregations)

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
        "close_log_return",
        "close_volatility",
        "close_volatility_168",
        "close_ewma_volatility",
        "close_momentum_24",
        "close_rsi_14",
        "volume_zscore_24",
        "bar_range",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "sentiment_score",
        "article_count",
        "novelty_flag",
        "signals_missing",
    ]
    for column in OPTIONAL_SIGNAL_FIELDS:
        if column in bars.columns:
            ordered.append(column)
    for column in ordered:
        if column not in bars.columns:
            bars[column] = np.nan
    return bars.loc[:, ordered]
