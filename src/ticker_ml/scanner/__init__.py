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
from .profiles import SCAN_PROFILES, ScanProfile, profile_for
from .render import profiles_table, suite_table
from .scan import (
    ScanError,
    ScanResult,
    ScanSpec,
    TickerInput,
    TickerRank,
    discover_tickers,
    run_scan,
    ticker_inputs,
)
from .score import (
    DEFAULT_REFERENCE_BARS,
    WEIGHT_PRESETS,
    ScoreComponents,
    ScoreStability,
    ScoreWeights,
    score_features,
    weights_for,
)
from .suite import ProfileSuiteEntry, ScannerSuiteResult, run_profile_suite

__all__ = [
    "DEFAULT_REFERENCE_BARS",
    "SCAN_PROFILES",
    "WEIGHT_PRESETS",
    "CorrelationExclusion",
    "ProfileSuiteEntry",
    "RankChange",
    "RankSnapshot",
    "ScanComparison",
    "ScanError",
    "ScanProfile",
    "ScanResult",
    "ScanSnapshot",
    "ScanSpec",
    "ScannerSuiteResult",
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
    "profile_for",
    "profiles_table",
    "return_correlation",
    "run_profile_suite",
    "run_scan",
    "score_features",
    "select_shortlist",
    "suite_table",
    "ticker_inputs",
    "weights_for",
]
