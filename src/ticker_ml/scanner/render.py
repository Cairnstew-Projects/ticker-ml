"""Plain-text ranking table for the scanner. No pandas or torch imports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..render import fmt_number

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .scan import ScanError, ScanSpec, TickerRank


def _pct(value: float, digits: int = 0) -> str:
    """Format a value that is already expressed in percent."""
    if value != value:  # NaN
        return "n/a"
    return f"{value:.{digits}f}"


def _share(value: float) -> str:
    """Format a 0-1 fraction as whole percent."""
    if value != value:  # NaN
        return "n/a"
    return f"{value * 100.0:.0f}"


def _component(value: float) -> str:
    """Components are 0-1 internally; the table prints whole percent."""
    return "n/a" if value != value else f"{value * 100.0:.0f}"


def scan_table(
    ranks: Sequence[TickerRank],
    spec: ScanSpec,
    errors: Sequence[ScanError] = (),
) -> str:
    """The scanner's main output: one row per ticker, worst-ineligible last."""
    header = (
        f"{'#':>3} {'ticker':<13} {'score':>5} "
        f"{'liq':>3} {'mov':>3} {'trn':>3} {'str':>3} {'nws':>3} {'qlt':>3} "
        f"{'last':>12} {'vol%':>6} {'acf':>6} {'news%':>5} {'status':>6}"
    )
    lines = [header, "-" * len(header)]
    for position, rank in enumerate(ranks, start=1):
        score = rank.score
        features = rank.features
        lines.append(
            f"{position:>3} {rank.label:<13} {score.total:>5.1f} "
            f"{_component(score.liquidity):>3} {_component(score.movement):>3} "
            f"{_component(score.trend):>3} {_component(score.structure):>3} "
            f"{_component(score.news):>3} {_component(score.quality):>3} "
            f"{fmt_number(features.last_close, 4):>12} "
            f"{_pct(features.realized_vol_pct, 2):>6} "
            f"{_pct(features.autocorrelation, 3):>6} "
            f"{_share(features.news_coverage):>5} "
            f"{'ok' if rank.eligible else 'skip':>6}"
        )

    weights = spec.weights
    lines.append("")
    lines.append(
        "weights: "
        + "  ".join(
            f"{name}={getattr(weights, name):.2f}"
            for name in ("liquidity", "movement", "trend", "structure", "news", "quality")
        )
    )
    for rank in ranks:
        if not rank.eligible:
            lines.append(f"  skip {rank.label}: {'; '.join(rank.reasons)}")
    for error in errors:
        lines.append(f"  error {error.label}: {error.message}")
    lines.append("")
    lines.append(
        "score is a ranking heuristic over the trailing lookback, not a forecast "
        "and not a trade recommendation."
    )
    return "\n".join(lines)


__all__ = ["scan_table"]
