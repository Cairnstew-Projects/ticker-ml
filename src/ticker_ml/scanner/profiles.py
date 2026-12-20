"""Named scanner profiles for different trading-strategy triage.

A profile bundles the scanner knobs that belong together for one strategy
family: the six component weights, the trailing lookback, eligibility floors,
stability windows, and optional shortlist/correlation caps. A profile changes
*what* the triage pass looks at; it never turns the score into a forecast or a
trade recommendation. Every weight vector is non-negative and sums to 1, and
the underlying component transforms stay bounded and monotone.

The four legacy weight presets (``balanced``, ``liquid``, ``momentum``,
``news``) are exposed as profiles too so ``--profile`` and ``--preset`` share
vocabulary. New strategy families get their own profiles with operational
defaults tuned to that family's holding horizon and failure modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .score import WEIGHT_PRESETS, ScoreWeights


@dataclass(frozen=True, slots=True)
class ScanProfile:
    """A named bundle of scanner weights, lookback, and eligibility defaults."""

    name: str
    strategy: str
    description: str
    weights: ScoreWeights
    lookback: int = 168
    min_bars: int = 200
    reference_bars: int = 720
    windows: int = 1
    min_dollar_volume: float | None = None
    max_stale: str | None = None
    shortlist: int | None = None
    max_correlation: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("profile name must not be empty")
        if not self.strategy.strip():
            raise ValueError(f"{self.name}: strategy must not be empty")
        if not self.description.strip():
            raise ValueError(f"{self.name}: description must not be empty")
        if self.lookback < 2:
            raise ValueError(f"{self.name}: lookback must be at least 2")
        if self.min_bars < self.lookback:
            raise ValueError(f"{self.name}: min_bars must be at least lookback")
        if self.reference_bars < self.min_bars:
            raise ValueError(f"{self.name}: reference_bars must be at least min_bars")
        if self.windows < 1:
            raise ValueError(f"{self.name}: windows must be at least 1")
        if self.min_dollar_volume is not None and self.min_dollar_volume < 0:
            raise ValueError(f"{self.name}: min_dollar_volume must be non-negative")
        if self.max_stale is not None:
            try:
                stale = pd.Timedelta(self.max_stale)
            except ValueError as exc:
                raise ValueError(
                    f"{self.name}: max_stale is not a valid duration: {self.max_stale!r}"
                ) from exc
            if not stale > pd.Timedelta(0):
                raise ValueError(f"{self.name}: max_stale must be a positive duration")
        if self.shortlist is not None and self.shortlist < 1:
            raise ValueError(f"{self.name}: shortlist must be at least 1")
        if self.max_correlation is not None and not 0.0 <= self.max_correlation <= 1.0:
            raise ValueError(f"{self.name}: max_correlation must be between 0 and 1")

    def spec_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :class:`ticker_ml.scanner.ScanSpec`."""
        return {
            "profile": self.name,
            "weights": self.weights,
            "lookback": self.lookback,
            "min_bars": self.min_bars,
            "reference_bars": self.reference_bars,
            "windows": self.windows,
            "min_dollar_volume": self.min_dollar_volume,
            "max_stale": self.max_stale,
            "shortlist": self.shortlist,
            "max_correlation": self.max_correlation,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "strategy": self.strategy,
            "description": self.description,
            "weights": self.weights.to_dict(),
            "lookback": self.lookback,
            "min_bars": self.min_bars,
            "reference_bars": self.reference_bars,
            "windows": self.windows,
            "min_dollar_volume": self.min_dollar_volume,
            "max_stale": self.max_stale,
            "shortlist": self.shortlist,
            "max_correlation": self.max_correlation,
        }


def _profiles() -> dict[str, ScanProfile]:
    entries = (
        ScanProfile(
            name="balanced",
            strategy="general",
            description="General due-diligence baseline across all six components.",
            weights=WEIGHT_PRESETS["balanced"],
            lookback=168,
            min_bars=200,
            reference_bars=720,
            windows=1,
        ),
        ScanProfile(
            name="liquid",
            strategy="execution",
            description=(
                "Liquidity-first screen for names that can be traded without deep slippage."
            ),
            weights=WEIGHT_PRESETS["liquid"],
            lookback=168,
            min_bars=200,
            reference_bars=720,
            min_dollar_volume=1_000_000.0,
            max_stale="48h",
        ),
        ScanProfile(
            name="momentum",
            strategy="momentum",
            description="Short-horizon continuation: recent move and structure over liquidity.",
            weights=WEIGHT_PRESETS["momentum"],
            lookback=168,
            min_bars=200,
            reference_bars=720,
            windows=3,
            min_dollar_volume=250_000.0,
            max_stale="24h",
            shortlist=10,
            max_correlation=0.8,
        ),
        ScanProfile(
            name="news",
            strategy="news-flow",
            description="News-aware ranking: coverage and sentiment intensity dominate.",
            weights=WEIGHT_PRESETS["news"],
            lookback=168,
            min_bars=200,
            reference_bars=720,
            windows=2,
            min_dollar_volume=100_000.0,
            max_stale="24h",
        ),
        ScanProfile(
            name="trend_following",
            strategy="trend-following",
            description=(
                "Longer-lookback trend persistence; stability windows and a correlation cap."
            ),
            weights=ScoreWeights(
                liquidity=0.20,
                movement=0.10,
                trend=0.35,
                structure=0.20,
                news=0.05,
                quality=0.10,
            ),
            lookback=336,
            min_bars=400,
            reference_bars=720,
            windows=3,
            min_dollar_volume=500_000.0,
            max_stale="72h",
            shortlist=10,
            max_correlation=0.7,
        ),
        ScanProfile(
            name="mean_reversion",
            strategy="mean-reversion",
            description=(
                "Short-lookback oscillation screen; check the signed autocorrelation column "
                "for negative values."
            ),
            weights=ScoreWeights(
                liquidity=0.20,
                movement=0.20,
                trend=0.05,
                structure=0.35,
                news=0.05,
                quality=0.15,
            ),
            lookback=48,
            min_bars=120,
            reference_bars=240,
            windows=3,
            min_dollar_volume=250_000.0,
            max_stale="24h",
        ),
        ScanProfile(
            name="breakout",
            strategy="breakout",
            description=(
                "Volatility-expansion screen for range breaks; inspect recent highs/lows "
                "before treating a candidate as a setup."
            ),
            weights=ScoreWeights(
                liquidity=0.15,
                movement=0.30,
                trend=0.25,
                structure=0.10,
                news=0.05,
                quality=0.15,
            ),
            lookback=72,
            min_bars=168,
            reference_bars=336,
            windows=2,
            min_dollar_volume=250_000.0,
            max_stale="24h",
        ),
        ScanProfile(
            name="volatility",
            strategy="volatility",
            description=(
                "High-movement opportunity screen with liquidity and quality counterweights."
            ),
            weights=ScoreWeights(
                liquidity=0.20,
                movement=0.35,
                trend=0.10,
                structure=0.15,
                news=0.05,
                quality=0.15,
            ),
            lookback=72,
            min_bars=168,
            reference_bars=336,
            windows=2,
            min_dollar_volume=250_000.0,
            max_stale="24h",
        ),
        ScanProfile(
            name="scalp",
            strategy="short-horizon",
            description=(
                "Fast-moving liquid names for short-horizon study; there is no order-book "
                "or spread input, so this is only a coarse prefilter."
            ),
            weights=ScoreWeights(
                liquidity=0.35,
                movement=0.25,
                trend=0.05,
                structure=0.10,
                news=0.05,
                quality=0.20,
            ),
            lookback=24,
            min_bars=96,
            reference_bars=240,
            windows=3,
            min_dollar_volume=1_000_000.0,
            max_stale="6h",
        ),
        ScanProfile(
            name="swing",
            strategy="swing",
            description="Multi-day swing candidates: balanced trend, movement, and structure.",
            weights=ScoreWeights(
                liquidity=0.20,
                movement=0.15,
                trend=0.25,
                structure=0.20,
                news=0.10,
                quality=0.10,
            ),
            lookback=168,
            min_bars=240,
            reference_bars=720,
            windows=3,
            min_dollar_volume=250_000.0,
            max_stale="48h",
            shortlist=10,
            max_correlation=0.7,
        ),
        ScanProfile(
            name="position",
            strategy="position",
            description=(
                "Longer-horizon study of persistent trends in liquid, well-documented names."
            ),
            weights=ScoreWeights(
                liquidity=0.30,
                movement=0.05,
                trend=0.30,
                structure=0.10,
                news=0.10,
                quality=0.15,
            ),
            lookback=336,
            min_bars=400,
            reference_bars=720,
            windows=3,
            min_dollar_volume=1_000_000.0,
            max_stale="7d",
            shortlist=10,
            max_correlation=0.7,
        ),
        ScanProfile(
            name="defensive",
            strategy="defensive",
            description=(
                "Downweights chase-y movement in favour of liquidity and data quality; "
                "check realized_vol_pct and max_drawdown_pct for the actual risk picture."
            ),
            weights=ScoreWeights(
                liquidity=0.30,
                movement=0.05,
                trend=0.10,
                structure=0.15,
                news=0.10,
                quality=0.30,
            ),
            lookback=168,
            min_bars=200,
            reference_bars=720,
            windows=3,
            min_dollar_volume=1_000_000.0,
            max_stale="72h",
        ),
        ScanProfile(
            name="diversified",
            strategy="portfolio",
            description=(
                "Balanced ranking with a capped, correlation-aware shortlist for breadth."
            ),
            weights=WEIGHT_PRESETS["balanced"],
            lookback=168,
            min_bars=200,
            reference_bars=720,
            windows=2,
            min_dollar_volume=250_000.0,
            max_stale="48h",
            shortlist=10,
            max_correlation=0.7,
        ),
        ScanProfile(
            name="data_quality",
            strategy="research-data",
            description=(
                "Completeness and history screen for research datasets quality-weighted over "
                "opportunity."
            ),
            weights=ScoreWeights(
                liquidity=0.20,
                movement=0.05,
                trend=0.05,
                structure=0.05,
                news=0.05,
                quality=0.60,
            ),
            lookback=168,
            min_bars=200,
            reference_bars=720,
            windows=1,
        ),
    )
    return {profile.name: profile for profile in entries}


SCAN_PROFILES: dict[str, ScanProfile] = _profiles()


def profile_for(name: str) -> ScanProfile:
    """Look up a profile by name, with an actionable error on a typo."""
    try:
        return SCAN_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown scan profile {name!r}; choose from {sorted(SCAN_PROFILES)}"
        ) from None


__all__ = [
    "SCAN_PROFILES",
    "ScanProfile",
    "profile_for",
]
