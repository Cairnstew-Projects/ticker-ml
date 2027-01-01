"""Subprocess adapters for the two sibling data producers.

`tickerkit` writes the price history; `ticker-news-signals` writes the canonical
sentiment vectors. Both are external commands on purpose — see
``data/frames.py`` for the file contract. A missing binary is a clear,
actionable :class:`SourceUnavailableError`, not an import error.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from .config import Config, normalize_timeframe, slugify_ticker
from .data.frames import (
    OPTIONAL_PRICE_COLUMNS,
    OPTIONAL_SIGNAL_FIELDS,
    PRICE_COLUMNS,
    SIGNAL_COLUMNS,
    save_prices,
    sidecar_path,
    signals_from_records,
    write_signals,
)
from .errors import DataContractError, SourceUnavailableError, TickerMLError
from .serialization import dumps_strict

TICKERKIT_HINT = (
    "tickerkit was not found. Install it "
    "(e.g. `nix run github:Cairnstew-Projects/tickerkit -- ...`) "
    "or point TICKER_ML_TICKERKIT at its executable."
)
NEWS_SIGNALS_HINT = (
    "ticker-news-signals was not found. Install it (e.g. `pip install -e ../ticker-news-signals`) "
    "or point TICKER_ML_NEWS_SIGNALS at its executable."
)


@dataclass(frozen=True, slots=True)
class FetchResult:
    frame: pd.DataFrame
    path: Path
    command: tuple[str, ...]

    @property
    def meta_path(self) -> Path:
        return sidecar_path(self.path)


def _resolve(kind: str, configured: str | None, hint: str) -> str:
    candidate = configured or kind
    resolved = shutil.which(candidate)
    if resolved is None:
        raise SourceUnavailableError(hint)
    return resolved


def _argument(value: str, *, field: str) -> str:
    """Reject external arguments that could be parsed as options or controls."""
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("-")
        or any(char.isspace() or not char.isprintable() for char in value)
    ):
        raise DataContractError(
            f"invalid {field} {value!r}: must be non-empty without whitespace or a leading '-'"
        )
    return value


def resolve_tickerkit(config: Config | None = None) -> str:
    config = config or Config.from_env()
    return _resolve("tickerkit", config.tickerkit_bin, TICKERKIT_HINT)


def resolve_news_signals(config: Config | None = None) -> str:
    config = config or Config.from_env()
    return _resolve("ticker-news-signals", config.news_signals_bin, NEWS_SIGNALS_HINT)


def _run(command: list[str], timeout: float) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - resolve() catches this first
        raise SourceUnavailableError(f"command not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TickerMLError(
            f"{Path(command[0]).name} timed out after {timeout:.0f}s: {' '.join(command)}"
        ) from exc
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        detail = stderr[-2000:] or "(no stderr)"
        raise TickerMLError(f"{Path(command[0]).name} exited {completed.returncode}: {detail}")
    return completed.stdout


def _missing_shares(frame: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, float]:
    count = len(frame)
    shares: dict[str, float] = {}
    for column in columns:
        if count and column in frame.columns:
            missing = frame[column].isna().to_numpy(dtype="float64")
            shares[column] = float(missing.mean())
        else:
            shares[column] = 1.0
    return shares


def _write_sidecar(path: Path, payload: dict[str, Any]) -> Path:
    meta_path = sidecar_path(path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(dumps_strict(payload, sort_keys=True) + "\n")
    return meta_path


def _producer_coverage(payload: dict[str, Any], candles: list[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    consensus = payload.get("consensus")
    for container in (payload, consensus if isinstance(consensus, dict) else None):
        if not isinstance(container, dict):
            continue
        for key in ("coverage", "quality", "metadata", "provenance", "source_coverage"):
            if key in container and key not in found:
                found[key] = container[key]
    candle_fields = sorted(
        {
            str(key)
            for candle in candles
            for key in candle
            if key not in {"timestamp", *PRICE_COLUMNS, *OPTIONAL_PRICE_COLUMNS}
        }
    )
    if candle_fields:
        found["bar_fields"] = candle_fields
    return found


def _signal_producer_coverage(entry: dict[str, Any]) -> dict[str, Any]:
    """Compact producer coverage/quality block from a ``history`` envelope entry.

    Keys the producer did not supply stay explicitly ``None``/``null`` rather
    than being defaulted to fabricated counts.
    """
    quality = entry.get("data_quality")
    raw_series = entry.get("series")
    series: list[dict[str, Any]] | None = None
    if isinstance(raw_series, list):
        series = []
        for item in raw_series:
            if not isinstance(item, dict):
                continue
            entry_item = cast("dict[str, Any]", item)
            articles = entry_item.get("articles")
            coverage = entry_item.get("coverage")
            provenance = entry_item.get("provenance")
            series.append(
                {
                    "source": entry_item.get("source"),
                    "granularity": entry_item.get("granularity"),
                    "article_count": len(articles) if isinstance(articles, list) else None,
                    "coverage": coverage if isinstance(coverage, dict) else None,
                    "provenance": provenance if isinstance(provenance, dict) else None,
                }
            )
    return {
        "data_quality": quality if isinstance(quality, dict) else None,
        "series": series,
    }


def _parse_history_envelope(stdout: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse ``ticker-news-signals history --json`` vectors and producer metadata."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise DataContractError(f"ticker-news-signals returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataContractError("ticker-news-signals returned JSON that is not an object")
    history = payload.get("history")
    if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
        raise DataContractError("ticker-news-signals history JSON must contain a 'history' list")
    if len(history) != 1:
        raise DataContractError(
            f"ticker-news-signals returned {len(history)} history result(s); expected 1"
        )
    entry = cast("dict[str, Any]", history[0])
    vectors = entry.get("vectors")
    if not isinstance(vectors, list):
        raise DataContractError("ticker-news-signals history result must contain a 'vectors' list")
    records: list[dict[str, Any]] = []
    for position, vector in enumerate(vectors, start=1):
        if not isinstance(vector, dict):
            raise DataContractError(f"ticker-news-signals vector {position} must be a JSON object")
        records.append(cast("dict[str, Any]", vector))
    return records, _signal_producer_coverage(entry)


def _candle_list(value: Any, *, source: str, field: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise DataContractError(f"{source}: history JSON {field} must be a list of objects")
    return value


def _ohlcv_candles(
    payload: dict[str, Any], *, source: str
) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
    consensus = payload.get("consensus")
    if consensus is not None:
        if not isinstance(consensus, dict):
            raise DataContractError(f"{source}: history JSON 'consensus' must be an object")
        candles = _candle_list(consensus.get("candles"), source=source, field="consensus.candles")
        if candles:
            return list(candles), {
                "candle_source": "consensus",
                "candle_series_kind": "ohlcv",
            }
    series_items = payload.get("series")
    if series_items is None:
        series_items = []
    if not isinstance(series_items, list):
        raise DataContractError(f"{source}: history JSON 'series' must be a list")
    fallback: tuple[list[dict[str, Any]], dict[str, str | None]] | None = None
    for position, series in enumerate(series_items):
        if not isinstance(series, dict):
            raise DataContractError(f"{source}: history JSON series[{position}] must be an object")
        candles = _candle_list(
            series.get("candles"), source=source, field=f"series[{position}].candles"
        )
        if not candles:
            continue
        raw_kind = series.get("kind")
        selected = {
            "candle_source": f"series[{position}]",
            "candle_series_kind": str(raw_kind) if raw_kind is not None else None,
        }
        if raw_kind == "ohlcv":
            return list(candles), selected
        if fallback is None:
            fallback = (list(candles), selected)
    if fallback is not None:
        return fallback
    raise DataContractError(f"{source}: history JSON contains no candles")


def _candles_to_frame(
    candles: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = pd.DataFrame.from_records(candles)
    if "timestamp" not in frame.columns or "close" not in frame.columns:
        raise DataContractError("history candles are missing 'timestamp' or 'close'")
    for column in (*PRICE_COLUMNS, *OPTIONAL_PRICE_COLUMNS):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        elif column in PRICE_COLUMNS:
            frame[column] = float("nan")
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    invalid_timestamps = int(timestamps.isna().sum())
    valid_timestamps = timestamps.notna()
    invalid_closes = int((valid_timestamps & frame["close"].isna()).sum())
    frame = frame.loc[valid_timestamps & frame["close"].notna()].copy()
    frame["timestamp"] = timestamps.loc[frame.index]
    frame = frame.sort_values("timestamp", kind="stable")
    duplicates = int(frame["timestamp"].duplicated(keep="last").sum())
    frame = frame.drop_duplicates("timestamp", keep="last")
    frame = frame.set_index("timestamp")
    frame.index.name = "timestamp"
    breakdown = {
        "duplicate_rows": duplicates,
        "invalid_timestamp_rows": invalid_timestamps,
        "invalid_close_rows": invalid_closes,
    }
    if frame.empty:
        raise DataContractError("history candles contained no usable rows")
    optional = [column for column in OPTIONAL_PRICE_COLUMNS if column in frame.columns]
    return frame.loc[:, [*PRICE_COLUMNS, *optional]], breakdown


def candles_to_frame(candles: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert tickerkit consensus candles into the canonical price frame."""
    frame, _ = _candles_to_frame(candles)
    return frame


def fetch_prices(
    ticker: str,
    *,
    timeframe: str = "1h",
    start: str | None = None,
    end: str | None = None,
    out: str | Path | None = None,
    config: Config | None = None,
) -> FetchResult:
    """Run ``tickerkit <ticker> --history --json`` and write a canonical CSV."""
    config = config or Config.from_env()
    ticker = _argument(ticker, field="ticker")
    timeframe = _argument(normalize_timeframe(timeframe), field="timeframe")
    binary = resolve_tickerkit(config)
    command = [binary, ticker, "--history", "--timeframe", timeframe, "--json"]
    if start:
        command += ["--start", _argument(start, field="start")]
    if end:
        command += ["--end", _argument(end, field="end")]

    stdout = _run(command, config.timeout_seconds)
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise DataContractError(f"tickerkit returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataContractError("tickerkit returned JSON that is not an object")

    candles, selected = _ohlcv_candles(payload, source="tickerkit")
    frame, breakdown = _candles_to_frame(candles)
    path = Path(out) if out is not None else config.prices_path(ticker, timeframe)
    save_prices(frame, path)
    producer = _producer_coverage(payload, candles)
    price_fields = (
        *PRICE_COLUMNS,
        *(column for column in OPTIONAL_PRICE_COLUMNS if column in frame.columns),
    )
    missing = _missing_shares(frame, price_fields)
    coverage = dict(producer)
    coverage.update(selected)
    coverage.update(breakdown)
    coverage.setdefault(
        "fields",
        {column: 1.0 - share for column, share in missing.items()},
    )
    if not frame.empty:
        coverage.setdefault("start", pd.Timestamp(str(frame.index.min())).isoformat())
        coverage.setdefault("end", pd.Timestamp(str(frame.index.max())).isoformat())
    _write_sidecar(
        path,
        {
            "ticker": ticker,
            "timeframe": timeframe,
            "command": list(command),
            "created_at": datetime.now(UTC).isoformat(),
            "input_rows": len(candles),
            "rows": len(frame),
            "dropped_rows": max(len(candles) - len(frame), 0),
            **breakdown,
            **selected,
            "missing_cells": missing,
            "coverage": coverage,
        },
    )
    return FetchResult(frame=frame, path=path, command=tuple(command))


def _signal_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    return signals_from_records(records, source="ticker-news-signals")


def _validate_signal_tickers(records: list[dict[str, Any]], *, ticker: str) -> None:
    expected = slugify_ticker(ticker)
    for position, record in enumerate(records, start=1):
        value = record.get("ticker")
        try:
            matches = isinstance(value, str) and slugify_ticker(value) == expected
        except ValueError:
            matches = False
        if not matches:
            raise DataContractError(
                f"ticker-news-signals record {position}: ticker {value!r} "
                f"does not match requested ticker {ticker!r}"
            )


def fetch_signals(
    ticker: str,
    *,
    start: str,
    end: str,
    granularity: str = "hour",
    out: str | Path | None = None,
    config: Config | None = None,
) -> FetchResult:
    """Run ``ticker-news-signals history`` and write canonical JSONL.

    Historical reconstruction uses the Wayback archive, so a sparse window is
    normal; the required fields are the five-field contract, with optional
    extended fields preserved when emitted. The command requests the JSON
    history envelope so the sidecar can keep the producer's ``data_quality``
    and per-source coverage alongside the canonical records. For live hourly
    vectors use ``ticker-news-signals pull --append`` from a timer and point
    ``--signals`` at the same file.
    """
    config = config or Config.from_env()
    ticker = _argument(ticker, field="ticker")
    start = _argument(start, field="start")
    end = _argument(end, field="end")
    granularity = _argument(granularity, field="granularity")
    binary = resolve_news_signals(config)
    command = [
        binary,
        "history",
        "--ticker",
        ticker,
        "--from",
        start,
        "--to",
        end,
        "--granularity",
        granularity,
        "--extended",
        "--json",
    ]
    stdout = _run(command, config.timeout_seconds)
    if not stdout.strip():
        raise TickerMLError(
            "ticker-news-signals returned no vectors for this window; "
            "the Wayback archive may be sparse — widen the window or use a live pull"
        )
    records, producer = _parse_history_envelope(stdout)
    if not records:
        raise TickerMLError(
            "ticker-news-signals returned no vectors for this window; "
            "the Wayback archive may be sparse — widen the window or use a live pull"
        )
    frame = _signal_frame(records)
    _validate_signal_tickers(records, ticker=ticker)

    path = Path(out) if out is not None else config.signals_path(ticker)
    write_signals(records, path)
    signal_columns = tuple(
        column
        for column in SIGNAL_COLUMNS
        if column in frame.columns or column in OPTIONAL_SIGNAL_FIELDS
    )
    missing = _missing_shares(frame, signal_columns)
    coverage = {
        "records": len(frame),
        "extended_fields": {
            field: (field in frame.columns and bool(frame[field].notna().any()))
            for field in OPTIONAL_SIGNAL_FIELDS
        },
        "producer": producer,
    }
    if not frame.empty:
        coverage["start"] = pd.Timestamp(str(frame.index.min())).isoformat()
        coverage["end"] = pd.Timestamp(str(frame.index.max())).isoformat()
    _write_sidecar(
        path,
        {
            "ticker": ticker,
            "timeframe": granularity,
            "granularity": granularity,
            "command": list(command),
            "created_at": datetime.now(UTC).isoformat(),
            "input_rows": len(records),
            "rows": len(frame),
            "dropped_rows": max(len(records) - len(frame), 0),
            "missing_cells": missing,
            "coverage": coverage,
        },
    )
    return FetchResult(frame=frame, path=path, command=tuple(command))


def available_sources(config: Config | None = None) -> dict[str, str | None]:
    """Report each sibling's resolved path (``None`` when unavailable)."""
    config = config or Config.from_env()
    return {
        "tickerkit": shutil.which(config.tickerkit_bin or "tickerkit"),
        "ticker-news-signals": shutil.which(config.news_signals_bin or "ticker-news-signals"),
    }
