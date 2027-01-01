"""Transparent 0-100 tradeability score for a scanned ticker.

Every component is a bounded, monotone transform of a raw feature. There is no
cross-sectional normalisation, so a ticker's score does not change when the
universe changes. The weights encode what "best" means; they are configuration,
not truth. A high score means "worth a closer look", never "buy".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..serialization import finite_or_none
from .features import TickerFeatures

SCORE_KEYS = ("liquidity", "movement", "trend", "structure", "news", "quality")


def _sat(value: float, scale: float) -> float:
    """Saturating map ``x / (x + scale)`` for ``x >= 0``; NaN/negative -> 0."""
    if not np.isfinite(value) or value <= 0:
        return 0.0
    return float(value / (value + scale))


def _log_score(value: float, low: float, high: float) -> float:
    """Map a dollar volume onto ``[0, 1]`` between two log10 anchors."""
    if not np.isfinite(value) or value <= 0:
        return 0.0
    position = (np.log10(value) - low) / (high - low)
    return float(min(max(position, 0.0), 1.0))


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """Relative importance of each component; must sum to 1."""

    liquidity: float = 0.25
    movement: float = 0.20
    trend: float = 0.15
    structure: float = 0.15
    news: float = 0.15
    quality: float = 0.10

    def __post_init__(self) -> None:
        for name in SCORE_KEYS:
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"weight {name!r} must be finite")
            if value < 0:
                raise ValueError(f"weight {name!r} must be non-negative")
        total = sum(getattr(self, name) for name in SCORE_KEYS)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1.0; got {total}")

    def to_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in SCORE_KEYS}


WEIGHT_PRESETS: dict[str, ScoreWeights] = {
    "balanced": ScoreWeights(),
    "liquid": ScoreWeights(
        liquidity=0.45, movement=0.15, trend=0.10, structure=0.10, news=0.10, quality=0.10
    ),
    "momentum": ScoreWeights(
        liquidity=0.15, movement=0.25, trend=0.35, structure=0.15, news=0.05, quality=0.05
    ),
    "news": ScoreWeights(
        liquidity=0.10, movement=0.15, trend=0.10, structure=0.20, news=0.35, quality=0.10
    ),
}


def weights_for(name: str) -> ScoreWeights:
    try:
        return WEIGHT_PRESETS[name]
    except KeyError:
        raise ValueError(
            f"unknown weight preset {name!r}; choose from {sorted(WEIGHT_PRESETS)}"
        ) from None


@dataclass(frozen=True, slots=True)
class ScoreComponents:
    """Each component in ``[0, 1]``; ``total`` is the weighted 0-100 score."""

    liquidity: float
    movement: float
    trend: float
    structure: float
    news: float
    quality: float
    total: float

    def to_dict(self) -> dict[str, float | None]:
        return {
            "liquidity": finite_or_none(self.liquidity),
            "movement": finite_or_none(self.movement),
            "trend": finite_or_none(self.trend),
            "structure": finite_or_none(self.structure),
            "news": finite_or_none(self.news),
            "quality": finite_or_none(self.quality),
            "total": finite_or_none(self.total),
        }


@dataclass(frozen=True, slots=True)
class ScoreStability:
    """Score spread over several non-overlapping trailing lookback windows.

    Each window is scored independently with the same weights and transforms.
    A high standard deviation means the rank came from one lucky window, not a
    persistent shape.
    """

    windows: int
    scores: tuple[float, ...]
    mean: float
    std: float
    minimum: float
    maximum: float

    def to_dict(self) -> dict[str, object]:
        return {
            "windows": self.windows,
            "scores": [finite_or_none(score) for score in self.scores],
            "mean": finite_or_none(self.mean),
            "std": finite_or_none(self.std),
            "minimum": finite_or_none(self.minimum),
            "maximum": finite_or_none(self.maximum),
        }


DEFAULT_REFERENCE_BARS = 720


def score_features(
    features: TickerFeatures,
    weights: ScoreWeights | None = None,
    *,
    reference_bars: int = DEFAULT_REFERENCE_BARS,
) -> ScoreComponents:
    """Apply the component transforms and the weighted sum."""
    weights = weights or ScoreWeights()
    if reference_bars < 1:
        raise ValueError("reference_bars must be positive")

    liquidity = _log_score(features.median_dollar_volume, low=4.0, high=8.0)
    movement = _sat(features.median_abs_return, 0.01)
    trend = _sat(abs(features.trend_pct) if np.isfinite(features.trend_pct) else float("nan"), 10.0)
    structure = _sat(
        abs(features.autocorrelation) if np.isfinite(features.autocorrelation) else float("nan"),
        0.25,
    )
    coverage = features.news_coverage if np.isfinite(features.news_coverage) else 0.0
    intensity = _sat(
        features.sentiment_intensity if np.isfinite(features.sentiment_intensity) else float("nan"),
        0.30,
    )
    news = float(min(max(coverage, 0.0), 1.0)) * intensity
    adequacy = min(1.0, features.bars / reference_bars)
    quality = 0.5 * adequacy + 0.5 * float(min(max(features.ohlc_completeness, 0.0), 1.0))

    components = {
        "liquidity": liquidity,
        "movement": movement,
        "trend": trend,
        "structure": structure,
        "news": news,
        "quality": quality,
    }
    total = 100.0 * sum(getattr(weights, name) * value for name, value in components.items())
    return ScoreComponents(**components, total=total)


__all__ = [
    "DEFAULT_REFERENCE_BARS",
    "SCORE_KEYS",
    "WEIGHT_PRESETS",
    "ScoreComponents",
    "ScoreStability",
    "ScoreWeights",
    "score_features",
    "weights_for",
]
