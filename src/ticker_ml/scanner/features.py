"""Descriptive per-ticker features used by the scanner.

Everything here is computed from the *aligned* frame produced by
:func:`ticker_ml.data.frames.align` over a trailing lookback window. The
features describe what a ticker looked like up to the last bar; they are not
forecasts and they carry no train/test split. The scan is triage for deeper
work, not an out-of-sample result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from ..errors import DataContractError
from .validation import finite_or_none

REQUIRED_COLUMNS = ("close", "close_return", "volume", "signals_missing")


def _finite(value: float) -> float:
    """Collapse ``inf`` to NaN so JSON stays valid and score transforms stay bounded."""
    return float(value) if np.isfinite(value) else float("nan")


@dataclass(frozen=True, slots=True)
class TickerFeatures:
    """One ticker's trailing-window statistics.

    ``nan`` means "not available" rather than zero. The scorer treats a NaN
    component as ineligible for credit; the warning tuple says why.
    """

    label: str
    bars: int
    lookback_bars: int
    expected_bars: int
    bar_coverage: float
    max_gap_bars: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    last_close: float
    median_dollar_volume: float
    median_abs_return: float
    realized_vol_pct: float
    trend_pct: float
    autocorrelation: float
    max_drawdown_pct: float
    news_coverage: float
    news_breadth: float
    sentiment_mean: float
    sentiment_intensity: float
    sentiment_disagreement: float
    ohlc_completeness: float
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "bars": self.bars,
            "lookback_bars": self.lookback_bars,
            "expected_bars": self.expected_bars,
            "bar_coverage": finite_or_none(self.bar_coverage),
            "max_gap_bars": self.max_gap_bars,
            "start": self.start.isoformat() if self.start is not None else None,
            "end": self.end.isoformat() if self.end is not None else None,
            "last_close": finite_or_none(self.last_close),
            "median_dollar_volume": finite_or_none(self.median_dollar_volume),
            "median_abs_return": finite_or_none(self.median_abs_return),
            "realized_vol_pct": finite_or_none(self.realized_vol_pct),
            "trend_pct": finite_or_none(self.trend_pct),
            "autocorrelation": finite_or_none(self.autocorrelation),
            "max_drawdown_pct": finite_or_none(self.max_drawdown_pct),
            "news_coverage": finite_or_none(self.news_coverage),
            "news_breadth": finite_or_none(self.news_breadth),
            "sentiment_mean": finite_or_none(self.sentiment_mean),
            "sentiment_intensity": finite_or_none(self.sentiment_intensity),
            "sentiment_disagreement": finite_or_none(self.sentiment_disagreement),
            "ohlc_completeness": finite_or_none(self.ohlc_completeness),
            "warnings": list(self.warnings),
        }


def _max_drawdown_pct(close: np.ndarray) -> float:
    running_peak = np.maximum.accumulate(close)
    safe_peak = np.where(running_peak == 0, np.nan, running_peak)
    drawdown = close / safe_peak - 1.0
    return float(np.nanmin(drawdown) * -100.0) if np.isfinite(drawdown).any() else float("nan")


def _index_ns(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(index.to_numpy(dtype="datetime64[ns]"), dtype=np.int64)


def _cadence(index: pd.DatetimeIndex) -> pd.Timedelta:
    if len(index) >= 2:
        deltas = np.diff(_index_ns(index))
        positive = deltas[deltas > 0]
        if positive.size:
            return cast(pd.Timedelta, pd.Timedelta(int(np.median(positive)), unit="ns"))
    return cast(pd.Timedelta, pd.Timedelta(hours=1))


def _observed_mean(window: pd.DataFrame, present: np.ndarray, column: str) -> float:
    if column not in window.columns:
        return float("nan")
    values = np.asarray(
        pd.to_numeric(window.loc[present, column], errors="coerce"), dtype=np.float64
    )
    finite = values[np.isfinite(values)]
    return _finite(float(finite.mean())) if finite.size else float("nan")


def compute_features(
    frame: pd.DataFrame,
    *,
    label: str,
    lookback: int,
) -> TickerFeatures:
    """Summarise the last ``lookback`` bars of an aligned frame.

    The frame must already be aligned by :func:`ticker_ml.data.frames.align`;
    the scanner never re-implements the join or the return calculation.
    Dollar volume prefers the producer's optional ``quote_volume`` field when
    present and falls back to ``close * volume`` per row.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataContractError(f"{label}: aligned frame is missing column(s) {missing}")
    if frame.empty:
        raise DataContractError(f"{label}: aligned frame is empty")

    ordered = frame.sort_index()
    window = ordered.tail(lookback)
    warnings: list[str] = []

    close = window["close"].to_numpy(dtype="float64")
    returns = window["close_return"].to_numpy(dtype="float64")
    returns = returns[np.isfinite(returns)]
    if returns.size < 2:
        warnings.append("too few returns for volatility/autocorrelation")

    volume = pd.to_numeric(window["volume"], errors="coerce")
    fallback_volume = (window["close"] * volume).replace([np.inf, -np.inf], np.nan)
    if "quote_volume" in window.columns:
        quote_volume = pd.Series(
            pd.to_numeric(window["quote_volume"], errors="coerce"),
            index=window.index,
            dtype="float64",
        )
        quote_values = np.asarray(quote_volume, dtype=np.float64)
        quote_volume = quote_volume.where(np.isfinite(quote_values), np.nan)
        dollar_volume = quote_volume.where(quote_volume.notna(), fallback_volume)
    else:
        dollar_volume = fallback_volume
    priced_volume = dollar_volume.dropna()
    median_dollar_volume = (
        _finite(float(np.median(priced_volume.to_numpy(dtype="float64"))))
        if not priced_volume.empty
        else float("nan")
    )
    if not np.isfinite(median_dollar_volume):
        warnings.append("volume unavailable; liquidity scores 0")

    first_close = float(close[0]) if close.size else float("nan")
    last_close = float(close[-1]) if close.size else float("nan")
    trend_pct = (
        (last_close / first_close - 1.0) * 100.0
        if np.isfinite(first_close) and first_close
        else float("nan")
    )

    if returns.size >= 3 and float(np.std(returns)) > 0:
        autocorrelation = _finite(float(pd.Series(returns).autocorr(lag=1)))
    else:
        autocorrelation = float("nan")
        warnings.append("returns are constant or too short; autocorrelation undefined")

    signals_missing = pd.to_numeric(window["signals_missing"], errors="coerce").fillna(1.0)
    news_coverage = float(1.0 - signals_missing.mean()) if len(signals_missing) else float("nan")
    present = signals_missing.to_numpy(dtype="float64") == 0.0
    sentiment = (
        pd.to_numeric(window.loc[present, "sentiment_score"], errors="coerce")
        .dropna()
        .to_numpy(dtype="float64")
    )
    observed = sentiment[np.isfinite(sentiment)]
    if observed.size:
        sentiment_mean = _finite(float(observed.mean()))
        sentiment_intensity = _finite(float(np.abs(observed).mean()))
    else:
        sentiment_mean = float("nan")
        sentiment_intensity = float("nan")
        warnings.append("no news vectors in the lookback window")
    news_breadth = _observed_mean(window, present, "source_count")
    sentiment_disagreement = _observed_mean(window, present, "sentiment_std")

    index = pd.DatetimeIndex(window.index)
    cadence = int(_cadence(pd.DatetimeIndex(ordered.index)).value)
    if len(index) > 1:
        stamps = _index_ns(index)
        span_ns = int(stamps[-1] - stamps[0])
        expected_bars = max(len(window), round(span_ns / cadence) + 1)
        max_step = int(np.max(np.diff(stamps)))
        max_gap_bars = max(1, round(max_step / cadence))
    else:
        expected_bars = len(window)
        max_gap_bars = 1
    bar_coverage = float(len(window) / expected_bars) if expected_bars else float("nan")
    if max_gap_bars > 1 or bar_coverage < 1.0:
        warnings.append(
            f"bar gaps: coverage {bar_coverage * 100:.0f}%, max gap {max_gap_bars} bar(s)"
        )

    ohlc_columns = [
        column for column in ("open", "high", "low", "volume") if column in window.columns
    ]
    if ohlc_columns:
        cells = window.loc[:, ohlc_columns]
        ohlc_completeness = float(cells.notna().to_numpy().mean())
    else:
        ohlc_completeness = 0.0
    if ohlc_completeness < 1.0:
        warnings.append(f"OHLCV fields are {ohlc_completeness * 100:.0f}% populated")

    index = pd.DatetimeIndex(window.index)
    return TickerFeatures(
        label=label,
        bars=len(ordered),
        lookback_bars=len(window),
        expected_bars=expected_bars,
        bar_coverage=_finite(bar_coverage),
        max_gap_bars=max_gap_bars,
        start=cast(pd.Timestamp, pd.Timestamp(str(index[0]))) if len(index) else None,
        end=cast(pd.Timestamp, pd.Timestamp(str(index[-1]))) if len(index) else None,
        last_close=last_close,
        median_dollar_volume=median_dollar_volume,
        median_abs_return=_finite(float(np.median(np.abs(returns))))
        if returns.size
        else float("nan"),
        realized_vol_pct=_finite(float(np.std(returns, ddof=1)) * 100.0)
        if returns.size > 1
        else float("nan"),
        trend_pct=_finite(trend_pct),
        autocorrelation=autocorrelation,
        max_drawdown_pct=_max_drawdown_pct(close),
        news_coverage=_finite(news_coverage),
        news_breadth=news_breadth,
        sentiment_mean=sentiment_mean,
        sentiment_intensity=sentiment_intensity,
        sentiment_disagreement=sentiment_disagreement,
        ohlc_completeness=ohlc_completeness,
        warnings=tuple(warnings),
    )
