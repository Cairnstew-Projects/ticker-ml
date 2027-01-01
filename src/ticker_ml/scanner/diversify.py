"""Correlation-aware shortlist selection for eligible scanner ranks.

The rank order is the primary preference; diversification only skips a candidate
when its trailing return correlation with an already-selected ticker is above the
threshold. Nothing here is a forecast: correlation describes overlap in the
lookback window, so a shortlist does not hold several copies of the same move.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..serialization import finite_or_none

#: Minimum overlapping return observations before a correlation counts.
MIN_CORRELATION_OBSERVATIONS = 2


@dataclass(frozen=True, slots=True)
class CorrelationExclusion:
    """A candidate skipped because it is too correlated with a selected ticker."""

    label: str
    correlated_with: str
    correlation: float

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "correlated_with": self.correlated_with,
            "correlation": finite_or_none(self.correlation),
        }


@dataclass(frozen=True, slots=True)
class ShortlistSelection:
    """The selected shortlist and the correlation skips that shaped it."""

    labels: tuple[str, ...]
    excluded: tuple[CorrelationExclusion, ...] = ()
    limit: int | None = None
    max_correlation: float | None = None
    profile: str | None = None
    timeframe: str | None = None
    as_of: str | None = None
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "labels": list(self.labels),
            "limit": self.limit,
            "max_correlation": finite_or_none(self.max_correlation)
            if self.max_correlation is not None
            else None,
            "profile": self.profile,
            "timeframe": self.timeframe,
            "as_of": self.as_of,
            "scores": {label: finite_or_none(score) for label, score in self.scores.items()},
            "excluded": [exclusion.to_dict() for exclusion in self.excluded],
        }


def return_correlation(
    left: pd.Series,
    right: pd.Series,
    *,
    min_observations: int = MIN_CORRELATION_OBSERVATIONS,
) -> float:
    """Pearson correlation of two return series on their overlapping timestamps.

    Returns ``nan`` when there are too few finite overlapping observations or a
    series has zero variance; callers treat unknown correlation as "do not skip".
    """
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2")
    if left.empty or right.empty:
        return float("nan")
    aligned_left, aligned_right = left.align(right, join="inner")
    x = aligned_left.to_numpy(dtype="float64")
    y = aligned_right.to_numpy(dtype="float64")
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < min_observations or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    correlation = float(np.corrcoef(x, y)[0, 1])
    return correlation if np.isfinite(correlation) else float("nan")


def select_shortlist(
    ranked_labels: Sequence[str],
    returns: Mapping[str, pd.Series],
    *,
    limit: int | None = None,
    max_correlation: float | None = None,
    min_observations: int = MIN_CORRELATION_OBSERVATIONS,
) -> ShortlistSelection:
    """Greedily pick eligible labels, skipping correlated overlap.

    ``ranked_labels`` must already be in preference order (typically the eligible
    ranks, best score first). With ``max_correlation`` set, a candidate is
    skipped when the strongest absolute correlation against any already-selected
    ticker exceeds the threshold. Missing/undefinable correlations never skip a
    candidate. ``limit`` caps the number selected; labels left out after the cap
    is reached are not reported as correlation exclusions.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if max_correlation is not None and not 0.0 <= max_correlation <= 1.0:
        raise ValueError("max_correlation must be between 0 and 1")

    selected: list[str] = []
    excluded: list[CorrelationExclusion] = []
    for label in ranked_labels:
        if limit is not None and len(selected) >= limit:
            break
        if max_correlation is not None and selected:
            candidate = returns.get(label)
            if candidate is not None:
                strongest_label = ""
                strongest_corr = 0.0
                for other in selected:
                    other_series = returns.get(other)
                    if other_series is None:
                        continue
                    correlation = return_correlation(
                        other_series, candidate, min_observations=min_observations
                    )
                    if np.isfinite(correlation) and abs(correlation) > abs(strongest_corr):
                        strongest_label = other
                        strongest_corr = correlation
                if strongest_label and abs(strongest_corr) > max_correlation:
                    excluded.append(
                        CorrelationExclusion(
                            label=label,
                            correlated_with=strongest_label,
                            correlation=float(strongest_corr),
                        )
                    )
                    continue
        selected.append(label)
    return ShortlistSelection(
        labels=tuple(selected),
        excluded=tuple(excluded),
        limit=limit,
        max_correlation=max_correlation,
    )


__all__ = [
    "MIN_CORRELATION_OBSERVATIONS",
    "CorrelationExclusion",
    "ShortlistSelection",
    "return_correlation",
    "select_shortlist",
]
