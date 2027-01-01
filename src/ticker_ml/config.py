"""Environment-driven configuration and path helpers."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .errors import DataContractError

DEFAULT_DATA_DIR = Path("data")
DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_TIMEOUT_SECONDS = 600.0

_TICKER_SLUG = re.compile(r"[^a-z0-9]+")


def slugify_ticker(ticker: str) -> str:
    """``BTC/USD`` -> ``BTC_USD``; ``eth-usd`` -> ``ETH_USD``."""
    slug = _TICKER_SLUG.sub("_", ticker.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"cannot derive a file name from ticker {ticker!r}")
    return slug.upper()


def normalize_timeframe(timeframe: str) -> str:
    """Validate a timeframe for use in canonical file names."""
    cleaned = timeframe.strip().lower()
    unsafe = any(char in "/\\*?[]" or char.isspace() or not char.isprintable() for char in cleaned)
    if not cleaned or cleaned in {".", ".."} or unsafe:
        raise DataContractError(f"invalid timeframe {timeframe!r}")
    return cleaned


def utc_stamp() -> str:
    """A filename-safe UTC timestamp, e.g. ``20261212T221500Z``."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _path_from_env(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else default


@dataclass(frozen=True, slots=True)
class Config:
    """Runtime paths and external-command settings.

    Everything can be overridden through the environment so a scheduled job and
    a developer shell share one code path:

    ``TICKER_ML_DATA_DIR``
        Where fetched canonical files live (default ``data``).
    ``TICKER_ML_RUNS_DIR``
        Where training runs are written (default ``runs``).
    ``TICKER_ML_TICKERKIT``
        Interpreter or absolute path for the tickerkit CLI (default: ``tickerkit``
        resolved on PATH).
    ``TICKER_ML_NEWS_SIGNALS``
        Path for the ticker-news-signals CLI (default: ``ticker-news-signals``).
    ``TICKER_ML_TIMEOUT``
        Seconds before an external source command is killed (default 600).
    """

    data_dir: Path = DEFAULT_DATA_DIR
    runs_dir: Path = DEFAULT_RUNS_DIR
    tickerkit_bin: str | None = None
    news_signals_bin: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")

    @classmethod
    def from_env(cls) -> Config:
        raw_timeout = os.environ.get("TICKER_ML_TIMEOUT")
        if raw_timeout:
            try:
                timeout = float(raw_timeout)
            except ValueError as exc:
                raise ValueError(
                    f"TICKER_ML_TIMEOUT must be a positive finite number; got {raw_timeout!r}"
                ) from exc
        else:
            timeout = DEFAULT_TIMEOUT_SECONDS
        return cls(
            data_dir=_path_from_env("TICKER_ML_DATA_DIR", DEFAULT_DATA_DIR),
            runs_dir=_path_from_env("TICKER_ML_RUNS_DIR", DEFAULT_RUNS_DIR),
            tickerkit_bin=os.environ.get("TICKER_ML_TICKERKIT") or None,
            news_signals_bin=os.environ.get("TICKER_ML_NEWS_SIGNALS") or None,
            timeout_seconds=timeout,
        )

    def prices_path(self, ticker: str, timeframe: str) -> Path:
        return (
            self.data_dir / f"{slugify_ticker(ticker)}_{normalize_timeframe(timeframe)}_prices.csv"
        )

    def signals_path(self, ticker: str) -> Path:
        return self.data_dir / f"{slugify_ticker(ticker)}_signals.jsonl"

    def run_path(self, name: str) -> Path:
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or any(not char.isprintable() for char in name)
        ):
            raise DataContractError(f"invalid run name {name!r}: use a single directory name")
        return self.runs_dir / name
