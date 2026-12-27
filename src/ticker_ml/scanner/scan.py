"""Universe discovery and the scan orchestration.

The scanner is a triage pass: load each ticker's canonical files, align them
with the same code path the trainer uses, summarise a trailing lookback, score
the summary, and rank. It never trains a model and never touches a future bar
when ``as_of`` is set.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from ..config import Config, normalize_timeframe, slugify_ticker, utc_stamp
from ..data.frames import align, load_prices, load_signals
from ..errors import DataContractError, TickerMLError
from .diversify import ShortlistSelection, select_shortlist
from .features import TickerFeatures, compute_features
from .profiles import SCAN_PROFILES, profile_for
from .render import scan_table
from .score import ScoreComponents, ScoreStability, ScoreWeights, score_features


@dataclass(frozen=True, slots=True)
class TickerInput:
    """The canonical files for one candidate."""

    label: str
    prices: Path
    signals: Path | None = None
    ticker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "ticker": self.ticker,
            "prices": str(self.prices),
            "signals": str(self.signals) if self.signals is not None else None,
        }


@dataclass(frozen=True, slots=True)
class ScanSpec:
    """What to measure and how to weigh it."""

    lookback: int = 168
    min_bars: int = 200
    reference_bars: int = 720
    timeframe: str = "1h"
    frequency: str | None = None
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    min_dollar_volume: float | None = None
    top: int | None = None
    windows: int = 1
    max_stale: pd.Timedelta | str | None = None
    shortlist: int | None = None
    max_correlation: float | None = None
    profile: str | None = None

    def __post_init__(self) -> None:
        if self.profile is not None and self.profile not in SCAN_PROFILES:
            raise ValueError(
                f"unknown scan profile {self.profile!r}; choose from {sorted(SCAN_PROFILES)}"
            )
        if self.lookback < 2:
            raise ValueError("lookback must be at least 2")
        if self.min_bars < self.lookback:
            raise ValueError("min_bars must be at least lookback")
        if self.reference_bars < self.min_bars:
            raise ValueError("reference_bars must be at least min_bars")
        if not self.timeframe.strip():
            raise ValueError("timeframe must not be empty")
        if self.min_dollar_volume is not None and self.min_dollar_volume < 0:
            raise ValueError("min_dollar_volume must be non-negative")
        if self.top is not None and self.top < 1:
            raise ValueError("top must be at least 1")
        if self.windows < 1:
            raise ValueError("windows must be at least 1")
        if self.shortlist is not None and self.shortlist < 1:
            raise ValueError("shortlist must be at least 1")
        if self.max_correlation is not None and not 0.0 <= self.max_correlation <= 1.0:
            raise ValueError("max_correlation must be between 0 and 1")
        if self.max_stale is not None:
            try:
                stale = pd.Timedelta(self.max_stale)
            except ValueError as exc:
                raise ValueError(f"max_stale is not a valid duration: {self.max_stale!r}") from exc
            if not stale > pd.Timedelta(0):
                raise ValueError("max_stale must be a positive duration")
            object.__setattr__(self, "max_stale", stale)

    @classmethod
    def from_profile(cls, name: str, **overrides: Any) -> ScanSpec:
        """Build a spec from a named profile; explicit overrides win.

        Passing a keyword with ``None`` clears that profile default where the
        field allows it (``min_dollar_volume``, ``max_stale``, ``shortlist``,
        ``max_correlation``). Unknown override keys raise ``TypeError``.
        """
        profile = profile_for(name)
        values = profile.spec_kwargs()
        known = {spec_field.name for spec_field in fields(cls)}
        for key, value in overrides.items():
            if key not in known:
                raise TypeError(f"unknown ScanSpec override: {key!r}")
            values[key] = value
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        stale = self.max_stale
        return {
            "profile": self.profile,
            "lookback": self.lookback,
            "min_bars": self.min_bars,
            "reference_bars": self.reference_bars,
            "timeframe": self.timeframe,
            "frequency": self.frequency,
            "min_dollar_volume": self.min_dollar_volume,
            "top": self.top,
            "windows": self.windows,
            "max_stale_seconds": float(stale.total_seconds()) if stale is not None else None,
            "shortlist": self.shortlist,
            "max_correlation": self.max_correlation,
            "weights": self.weights.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class TickerRank:
    """One scored candidate."""

    label: str
    eligible: bool
    reasons: tuple[str, ...]
    score: ScoreComponents
    features: TickerFeatures
    prices: Path | None = None
    signals: Path | None = None
    stability: ScoreStability | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "eligible": self.eligible,
            "reasons": list(self.reasons),
            "score": self.score.to_dict(),
            "stability": self.stability.to_dict() if self.stability is not None else None,
            "features": self.features.to_dict(),
            "prices": str(self.prices) if self.prices is not None else None,
            "signals": str(self.signals) if self.signals is not None else None,
        }


@dataclass(frozen=True, slots=True)
class ScanError:
    label: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "message": self.message}


@dataclass(frozen=True, slots=True)
class ScanResult:
    spec: ScanSpec
    ranks: tuple[TickerRank, ...]
    errors: tuple[ScanError, ...]
    table: str
    run_dir: Path
    created_at: str
    as_of: str | None = None
    shortlist: ShortlistSelection = field(default_factory=lambda: ShortlistSelection(labels=()))

    @property
    def eligible(self) -> tuple[TickerRank, ...]:
        return tuple(rank for rank in self.ranks if rank.eligible)

    @property
    def best(self) -> TickerRank | None:
        return self.ranks[0] if self.ranks else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "as_of": self.as_of,
            "spec": self.spec.to_dict(),
            "universe": len(self.ranks) + len(self.errors),
            "scanned": len(self.ranks),
            "eligible": len(self.eligible),
            "signals_present": {rank.label: rank.signals is not None for rank in self.ranks},
            "news_coverage": {rank.label: rank.features.news_coverage for rank in self.ranks},
            "ranking": [rank.to_dict() for rank in self.ranks],
            "shortlist": self.shortlist.to_dict(),
            "errors": [error.to_dict() for error in self.errors],
        }


def discover_tickers(data_dir: str | Path, timeframe: str = "1h") -> tuple[TickerInput, ...]:
    """Find ``<LABEL>_<timeframe>_prices.csv`` files and their sibling signals."""
    folder = Path(data_dir)
    if not folder.is_dir():
        raise DataContractError(f"data directory not found: {folder}")
    suffix = f"_{normalize_timeframe(timeframe)}_prices.csv"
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
    cleaned = normalize_timeframe(timeframe)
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


def _as_of_frame(frame: pd.DataFrame, as_of: pd.Timestamp | str | None) -> pd.DataFrame:
    if as_of is None:
        return frame
    stamp = pd.Timestamp(as_of)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    cut = frame.loc[frame.index <= stamp.tz_convert("UTC")]
    if cut.empty:
        raise DataContractError(f"no bars at or before as_of={stamp.isoformat()}")
    return cut


def _stale_reference(as_of: pd.Timestamp | str | None) -> pd.Timestamp:
    if as_of is None:
        return pd.Timestamp.now(tz="UTC")
    stamp = pd.Timestamp(as_of)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return cast(pd.Timestamp, stamp.tz_convert("UTC"))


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
        "start",
        "end",
        "lookback_bars",
        "warnings",
        "signals",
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
                    "start": features.start.isoformat() if features.start is not None else "",
                    "end": features.end.isoformat() if features.end is not None else "",
                    "lookback_bars": features.lookback_bars,
                    "warnings": "; ".join(features.warnings),
                    "signals": rank.signals is not None,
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
    as_of_text = str(as_of) if as_of is not None else None
    shortlist_scores = {rank.label: rank.score.total for rank in ordered}
    selection = select_shortlist(
        [rank.label for rank in ordered if rank.eligible],
        returns,
        limit=spec.shortlist,
        max_correlation=spec.max_correlation,
    )
    selection = replace(
        selection,
        profile=spec.profile,
        timeframe=spec.timeframe,
        as_of=as_of_text,
        scores={label: shortlist_scores[label] for label in selection.labels},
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
        as_of=as_of_text,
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
