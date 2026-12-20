"""Subprocess adapters for the two sibling data producers.

`tickerkit` writes the price history; `ticker-news-signals` writes the canonical
sentiment vectors. Both are external commands on purpose — see
``data/frames.py`` for the file contract. A missing binary is a clear,
actionable :class:`SourceUnavailableError`, not an import error.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config, normalize_timeframe, slugify_ticker
from .data.frames import (
    parse_signal_lines,
    save_prices,
    signals_from_records,
    write_signals,
)
from .errors import DataContractError, SourceUnavailableError, TickerMLError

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


def _resolve(kind: str, configured: str | None, hint: str) -> str:
    candidate = configured or kind
    resolved = shutil.which(candidate)
    if resolved is None:
        raise SourceUnavailableError(hint)
    return resolved


def resolve_tickerkit(config: Config | None = None) -> str:
    config = config or Config.from_env()
    return _resolve("tickerkit", config.tickerkit_bin, TICKERKIT_HINT)


def resolve_news_signals(config: Config | None = None) -> str:
    config = config or Config.from_env()
    return _resolve("ticker-news-signals", config.news_signals_bin, NEWS_SIGNALS_HINT)


def _run(command: list[str], timeout: float) -> str:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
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


def _candle_list(value: object, *, source: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    if any(not isinstance(item, dict) for item in value):
        raise DataContractError(f"{source}: history candles must be JSON objects")
    return list(value)


def _ohlcv_candles(payload: dict[str, Any], *, source: str) -> list[dict[str, Any]]:
    consensus = payload.get("consensus")
    if isinstance(consensus, dict):
        candles = _candle_list(consensus.get("candles"), source=source)
        if candles:
            return candles
    raw_series = payload.get("series")
    if raw_series is None:
        raw_series = []
    if not isinstance(raw_series, list):
        raise DataContractError(f"{source}: history JSON 'series' must be a list")
    series_list: list[dict[str, Any]] = []
    for item in raw_series:
        if not isinstance(item, dict):
            raise DataContractError(f"{source}: history JSON 'series' entries must be objects")
        series_list.append(item)
    for series in series_list:
        if series.get("kind") == "ohlcv":
            candles = _candle_list(series.get("candles"), source=source)
            if candles:
                return candles
    for series in series_list:
        candles = _candle_list(series.get("candles"), source=source)
        if candles:
            return candles
    raise DataContractError(f"{source}: history JSON contains no candles")


def candles_to_frame(candles: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert tickerkit consensus candles into the canonical price frame."""
    frame = pd.DataFrame.from_records(candles)
    if "timestamp" not in frame.columns or "close" not in frame.columns:
        raise DataContractError("history candles are missing 'timestamp' or 'close'")
    for column in ("open", "high", "low", "close", "volume"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            frame[column] = float("nan")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    usable_close = frame["close"].notna() & np.isfinite(frame["close"])
    frame = frame.loc[frame["timestamp"].notna() & usable_close]
    frame = frame.sort_values("timestamp", kind="stable")
    frame = frame.drop_duplicates("timestamp", keep="last")
    frame = frame.set_index("timestamp")
    frame.index.name = "timestamp"
    if frame.empty:
        raise DataContractError("history candles contained no usable rows")
    return frame.loc[:, ["open", "high", "low", "close", "volume"]]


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
    slugify_ticker(ticker)
    timeframe = normalize_timeframe(timeframe)
    binary = resolve_tickerkit(config)
    command = [binary, ticker, "--history", "--timeframe", timeframe, "--json"]
    if start:
        command += ["--start", start]
    if end:
        command += ["--end", end]

    stdout = _run(command, config.timeout_seconds)
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise DataContractError(f"tickerkit returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataContractError("tickerkit returned JSON that is not an object")

    frame = candles_to_frame(_ohlcv_candles(payload, source="tickerkit"))
    path = Path(out) if out is not None else config.prices_path(ticker, timeframe)
    save_prices(frame, path)
    return FetchResult(frame=frame, path=path, command=tuple(command))


def _signal_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    return signals_from_records(records, source="ticker-news-signals")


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
    normal; the file is still the five-field contract. For live hourly vectors
    use ``ticker-news-signals pull --append`` from a timer and point
    ``--signals`` at the same file.
    """
    config = config or Config.from_env()
    slugify_ticker(ticker)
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
    ]
    stdout = _run(command, config.timeout_seconds)
    records = parse_signal_lines(
        stdout,
        location_for=lambda lineno: f"ticker-news-signals line {lineno}",
    )
    if not records:
        raise TickerMLError(
            "ticker-news-signals returned no vectors for this window; "
            "the Wayback archive may be sparse — widen the window or use a live pull"
        )

    frame = _signal_frame(records)
    path = Path(out) if out is not None else config.signals_path(ticker)
    write_signals(records, path)
    return FetchResult(frame=frame, path=path, command=tuple(command))


def available_sources(config: Config | None = None) -> dict[str, str | None]:
    """Report each sibling's resolved path (``None`` when unavailable)."""
    config = config or Config.from_env()
    return {
        "tickerkit": shutil.which(config.tickerkit_bin or "tickerkit"),
        "ticker-news-signals": shutil.which(config.news_signals_bin or "ticker-news-signals"),
    }
