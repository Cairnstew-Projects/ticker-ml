"""Candidate scanner: rank a universe of tickers for closer study.

A scan is descriptive triage, not a forecast. It reads the same canonical files
the trainer reads, summarises a trailing lookback, and ranks tickers by a
transparent weighted score so the next forecasting or RL run starts from a
defensible shortlist instead of the whole universe.
"""

from __future__ import annotations

from .compare import (
    RankChange,
    RankSnapshot,
    ScanComparison,
    ScanSnapshot,
    compare_scans,
)
from .diversify import (
    CorrelationExclusion,
    ShortlistSelection,
    return_correlation,
    select_shortlist,
)
from .features import TickerFeatures, compute_features
from .scan import discover_tickers, run_scan, ticker_inputs
from .score import (
    DEFAULT_REFERENCE_BARS,
    WEIGHT_PRESETS,
    ScoreComponents,
    ScoreStability,
    ScoreWeights,
    score_features,
    weights_for,
)
from .types import (
    ScanError,
    ScanResult,
    ScanSpec,
    TickerInput,
    TickerRank,
)

__all__ = [
    "DEFAULT_REFERENCE_BARS",
    "WEIGHT_PRESETS",
    "CorrelationExclusion",
    "RankChange",
    "RankSnapshot",
    "ScanComparison",
    "ScanError",
    "ScanResult",
    "ScanSnapshot",
    "ScanSpec",
    "ScoreComponents",
    "ScoreStability",
    "ScoreWeights",
    "ShortlistSelection",
    "TickerFeatures",
    "TickerInput",
    "TickerRank",
    "compare_scans",
    "compute_features",
    "discover_tickers",
    "return_correlation",
    "run_scan",
    "score_features",
    "select_shortlist",
    "ticker_inputs",
    "weights_for",
]
