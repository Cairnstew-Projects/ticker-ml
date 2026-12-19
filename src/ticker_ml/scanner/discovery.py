"""Discovery of canonical scanner inputs from a data directory or explicit tickers."""

from __future__ import annotations

from pathlib import Path

from ..config import Config, normalize_timeframe, slugify_ticker
from ..errors import DataContractError
from .types import TickerInput


def _check_timeframe(timeframe: str) -> str:
    try:
        return normalize_timeframe(timeframe)
    except ValueError as exc:
        raise DataContractError(str(exc)) from None


def discover_tickers(data_dir: str | Path, timeframe: str = "1h") -> tuple[TickerInput, ...]:
    """Find ``<LABEL>_<timeframe>_prices.csv`` files and their sibling signals."""
    folder = Path(data_dir)
    if not folder.is_dir():
        raise DataContractError(f"data directory not found: {folder}")
    suffix = f"_{_check_timeframe(timeframe)}_prices.csv"
    candidates: list[TickerInput] = []
    for path in sorted(folder.glob(f"*{suffix}")):
        label = path.name[: -len(suffix)]
        if not label:
            continue
        signals = folder / f"{label}_signals.jsonl"
        candidates.append(
            TickerInput(
                label=label,
                prices=path,
                signals=signals if signals.is_file() else None,
            )
        )
    return tuple(candidates)


def ticker_inputs(
    tickers: list[str] | tuple[str, ...],
    *,
    timeframe: str,
    config: Config | None = None,
) -> tuple[TickerInput, ...]:
    """Build canonical paths for explicitly named tickers."""
    config = config or Config.from_env()
    cleaned = _check_timeframe(timeframe)
    seen: set[str] = set()
    inputs: list[TickerInput] = []
    for ticker in tickers:
        label = slugify_ticker(ticker)
        if label in seen:
            continue
        seen.add(label)
        signals = config.signals_path(ticker)
        inputs.append(
            TickerInput(
                label=label,
                prices=config.prices_path(ticker, cleaned),
                signals=signals if signals.is_file() else None,
                ticker=ticker,
            )
        )
    return tuple(inputs)


__all__ = ["discover_tickers", "ticker_inputs"]
