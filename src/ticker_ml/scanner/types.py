"""Scanner value types: inputs, specs, ranks, and results.

These frozen records are the scanner's public data model and are re-exported
from :mod:`ticker_ml.scanner.scan` for compatibility. Discovery, scoring, and
file persistence stay in ``scan.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .diversify import ShortlistSelection
from .features import TickerFeatures
from .score import ScoreComponents, ScoreStability, ScoreWeights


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

    def __post_init__(self) -> None:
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

    def to_dict(self) -> dict[str, Any]:
        stale = self.max_stale
        return {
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
            "spec": self.spec.to_dict(),
            "universe": len(self.ranks) + len(self.errors),
            "scanned": len(self.ranks),
            "eligible": len(self.eligible),
            "ranking": [rank.to_dict() for rank in self.ranks],
            "shortlist": self.shortlist.to_dict(),
            "errors": [error.to_dict() for error in self.errors],
        }
