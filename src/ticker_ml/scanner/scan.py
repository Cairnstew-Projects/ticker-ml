"""Universe discovery and the scan orchestration.

The scanner is a triage pass: load each ticker's canonical files, align them
with the same code path the trainer uses, summarise a trailing lookback, score
the summary, and rank. It never trains a model and never touches a future bar
when ``as_of`` is set.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from ..config import Config, normalize_timeframe, slugify_ticker, utc_stamp
from ..data.frames import align, load_prices, load_signals
from ..errors import DataContractError, TickerMLError
from .diversify import select_shortlist
from .features import TickerFeatures, compute_features
from .render import scan_table
from .score import ScoreStability, score_features
from .types import ScanError, ScanResult, ScanSpec, TickerInput, TickerRank


def _check_timeframe(timeframe: str) -> str:
    try:
        return normalize_timeframe(timeframe)
    except ValueError as exc:
        raise DataContractError(str(exc)) from exc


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


def _parse_as_of(as_of: pd.Timestamp | str | None) -> pd.Timestamp | None:
    if as_of is None:
        return None
    try:
        stamp = pd.Timestamp(as_of)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"invalid as_of timestamp {as_of!r}: {exc}") from exc
    if pd.isna(stamp):
        raise DataContractError(f"invalid as_of timestamp {as_of!r}")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return cast(pd.Timestamp, stamp.tz_convert("UTC"))


def _as_of_frame(frame: pd.DataFrame, as_of: pd.Timestamp | str | None) -> pd.DataFrame:
    stamp = _parse_as_of(as_of)
    if stamp is None:
        return frame
    cut = frame.loc[frame.index <= stamp]
    if cut.empty:
        raise DataContractError(f"no bars at or before as_of={stamp.isoformat()}")
    return cut


def _stale_reference(as_of: pd.Timestamp | str | None) -> pd.Timestamp:
    stamp = _parse_as_of(as_of)
    if stamp is None:
        return pd.Timestamp.now(tz="UTC")
    return stamp


def _format_duration(delta: pd.Timedelta) -> str:
    total = delta.total_seconds()
    if total >= 24 * 3600 and total % 3600 == 0:
        return f"{total / (24 * 3600):.1f}d"
    if total >= 3600:
        return f"{total / 3600:.1f}h"
    return f"{total / 60:.1f}m"


def _eligibility(
    features: TickerFeatures,
    spec: ScanSpec,
    as_of: pd.Timestamp | str | None = None,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if features.bars < spec.min_bars:
        reasons.append(f"only {features.bars} bars (need {spec.min_bars})")
    if not np.isfinite(features.last_close) or features.last_close <= 0:
        reasons.append("last close is not a positive price")
    if spec.min_dollar_volume is not None:
        volume = features.median_dollar_volume
        if not np.isfinite(volume):
            reasons.append("liquidity floor set but volume is unavailable")
        elif volume < spec.min_dollar_volume:
            reasons.append(
                f"median dollar volume {volume:.0f} below floor {spec.min_dollar_volume:.0f}"
            )
    if spec.max_stale is not None:
        stale = cast(pd.Timedelta, pd.Timedelta(spec.max_stale))
        if features.end is None:
            reasons.append("staleness gate set but no bar timestamp is available")
        else:
            reference = _stale_reference(as_of)
            age = cast(pd.Timedelta, reference - features.end)
            if age > stale:
                reasons.append(
                    f"last bar {features.end.isoformat()} is {_format_duration(age)} old "
                    f"(max stale {_format_duration(stale)})"
                )
    return tuple(reasons)


def _score_stability(frame: pd.DataFrame, label: str, spec: ScanSpec) -> ScoreStability | None:
    """Score up to ``spec.windows`` non-overlapping trailing lookback windows."""
    if spec.windows <= 1:
        return None
    ordered = frame.sort_index()
    total_bars = len(ordered)
    lookback = spec.lookback
    scores: list[float] = []
    for index in range(spec.windows):
        end = total_bars - index * lookback
        start = end - lookback
        if start < 0:
            break
        window = ordered.iloc[start:end]
        features = compute_features(window, label=label, lookback=lookback)
        scores.append(
            score_features(features, spec.weights, reference_bars=spec.reference_bars).total
        )
    if len(scores) < 2:
        return None
    values = np.asarray(scores, dtype="float64")
    return ScoreStability(
        windows=len(scores),
        scores=tuple(float(value) for value in values),
        mean=float(values.mean()),
        std=float(values.std()),
        minimum=float(values.min()),
        maximum=float(values.max()),
    )


@dataclass(frozen=True, slots=True)
class _ScanEntry:
    rank: TickerRank
    returns: pd.Series


def _lookback_returns(frame: pd.DataFrame, lookback: int) -> pd.Series:
    ordered = frame.sort_index()
    window = ordered.tail(lookback)
    values = np.asarray(pd.to_numeric(window["close_return"], errors="coerce"), dtype=np.float64)
    return pd.Series(values, index=pd.DatetimeIndex(window.index), name="close_return")


def _scan_one(item: TickerInput, spec: ScanSpec, as_of: pd.Timestamp | str | None) -> _ScanEntry:
    if not item.prices.is_file():
        raise DataContractError(f"{item.label}: prices file not found: {item.prices}")
    prices = load_prices(item.prices)
    signals = None
    if item.signals is not None and item.signals.is_file():
        signals = load_signals(item.signals)
    frame = _as_of_frame(align(prices, signals, frequency=spec.frequency), as_of)
    features = compute_features(frame, label=item.label, lookback=spec.lookback)
    components = score_features(features, spec.weights, reference_bars=spec.reference_bars)
    reasons = _eligibility(features, spec, as_of)
    rank = TickerRank(
        label=item.label,
        eligible=not reasons,
        reasons=reasons,
        score=components,
        features=features,
        prices=item.prices,
        signals=item.signals,
        stability=_score_stability(frame, item.label, spec),
    )
    return _ScanEntry(rank=rank, returns=_lookback_returns(frame, spec.lookback))


def _csv_number(value: float) -> str:
    """CSV-friendly number: NaN becomes an empty cell, not the string ``nan``."""
    if not np.isfinite(value):
        return ""
    return repr(float(value))


def _write_csv(ranks: tuple[TickerRank, ...], path: Path) -> None:
    columns = [
        "rank",
        "label",
        "eligible",
        "score",
        "reasons",
        "liquidity",
        "movement",
        "trend",
        "structure",
        "news",
        "quality",
        "bars",
        "last_close",
        "median_dollar_volume",
        "realized_vol_pct",
        "trend_pct",
        "autocorrelation",
        "max_drawdown_pct",
        "news_coverage",
        "sentiment_mean",
        "sentiment_intensity",
        "ohlc_completeness",
        "stability_windows",
        "score_mean",
        "score_std",
        "score_min",
        "score_max",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for position, rank in enumerate(ranks, start=1):
            features = rank.features
            stability = rank.stability
            writer.writerow(
                {
                    "rank": position,
                    "label": rank.label,
                    "eligible": rank.eligible,
                    "score": f"{rank.score.total:.2f}",
                    "reasons": "; ".join(rank.reasons),
                    "liquidity": f"{rank.score.liquidity:.3f}",
                    "movement": f"{rank.score.movement:.3f}",
                    "trend": f"{rank.score.trend:.3f}",
                    "structure": f"{rank.score.structure:.3f}",
                    "news": f"{rank.score.news:.3f}",
                    "quality": f"{rank.score.quality:.3f}",
                    "bars": features.bars,
                    "last_close": _csv_number(features.last_close),
                    "median_dollar_volume": _csv_number(features.median_dollar_volume),
                    "realized_vol_pct": _csv_number(features.realized_vol_pct),
                    "trend_pct": _csv_number(features.trend_pct),
                    "autocorrelation": _csv_number(features.autocorrelation),
                    "max_drawdown_pct": _csv_number(features.max_drawdown_pct),
                    "news_coverage": _csv_number(features.news_coverage),
                    "sentiment_mean": _csv_number(features.sentiment_mean),
                    "sentiment_intensity": _csv_number(features.sentiment_intensity),
                    "ohlc_completeness": _csv_number(features.ohlc_completeness),
                    "stability_windows": stability.windows if stability is not None else "",
                    "score_mean": (_csv_number(stability.mean) if stability is not None else ""),
                    "score_std": (_csv_number(stability.std) if stability is not None else ""),
                    "score_min": (_csv_number(stability.minimum) if stability is not None else ""),
                    "score_max": (_csv_number(stability.maximum) if stability is not None else ""),
                }
            )


def run_scan(
    inputs: tuple[TickerInput, ...] | None = None,
    *,
    spec: ScanSpec | None = None,
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    as_of: pd.Timestamp | str | None = None,
    config: Config | None = None,
) -> ScanResult:
    """Scan a universe and write ``scan.json`` + ``ranking.csv``.

    ``inputs=None`` discovers canonical files under ``data_dir`` (or the
    configured data directory). A bad file is recorded in ``errors`` and does
    not abort the rest of the scan.
    """
    spec = spec or ScanSpec()
    config = config or Config.from_env()
    as_of = _parse_as_of(as_of)
    folder = Path(data_dir) if data_dir is not None else config.data_dir
    items = inputs if inputs is not None else discover_tickers(folder, spec.timeframe)
    if not items:
        raise TickerMLError(
            f"no canonical prices files found in {folder} for timeframe {spec.timeframe!r}; "
            "run `ticker-ml fetch` first or pass tickers explicitly"
        )

    entries: list[_ScanEntry] = []
    errors: list[ScanError] = []
    for item in items:
        try:
            entries.append(_scan_one(item, spec, as_of))
        except (DataContractError, ValueError) as exc:
            errors.append(ScanError(label=item.label, message=str(exc)))

    entries.sort(
        key=lambda entry: (
            not entry.rank.eligible,
            -entry.rank.score.total,
            entry.rank.label,
        )
    )
    ordered = tuple(entry.rank for entry in entries)
    shown = ordered[: spec.top] if spec.top is not None else ordered
    returns = {entry.rank.label: entry.returns for entry in entries}
    selection = select_shortlist(
        [rank.label for rank in ordered if rank.eligible],
        returns,
        limit=spec.shortlist,
        max_correlation=spec.max_correlation,
    )

    run_dir = (
        Path(out_dir) if out_dir is not None else config.runs_dir / "scans" / f"scan-{utc_stamp()}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).isoformat()
    result = ScanResult(
        spec=spec,
        ranks=ordered,
        errors=tuple(errors),
        table=scan_table(shown, spec, tuple(errors), selection),
        run_dir=run_dir,
        created_at=created_at,
        shortlist=selection,
    )
    (run_dir / "scan.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    (run_dir / "shortlist.json").write_text(json.dumps(selection.to_dict(), indent=2) + "\n")
    (run_dir / "shortlist.txt").write_text("".join(f"{label}\n" for label in selection.labels))
    _write_csv(ordered, run_dir / "ranking.csv")
    return result


__all__ = [
    "ScanError",
    "ScanResult",
    "ScanSpec",
    "TickerInput",
    "TickerRank",
    "discover_tickers",
    "run_scan",
    "ticker_inputs",
]
