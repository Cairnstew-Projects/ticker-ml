"""Plain-text ranking table for the scanner. No pandas or torch imports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..render import fmt_number

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .diversify import ShortlistSelection
    from .profiles import ScanProfile
    from .scan import ScanError, ScanSpec, TickerRank
    from .suite import ScannerSuiteResult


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


def _stability(value: float) -> str:
    """Score standard deviation across windows, or n/a when not computed."""
    if value != value:  # NaN
        return "n/a"
    return f"{value:.1f}"


def scan_table(
    ranks: Sequence[TickerRank],
    spec: ScanSpec,
    errors: Sequence[ScanError] = (),
    shortlist: ShortlistSelection | None = None,
) -> str:
    """The scanner's main output: one row per ticker, worst-ineligible last."""
    show_stability = spec.windows > 1 or any(rank.stability is not None for rank in ranks)
    header = (
        f"{'#':>3} {'ticker':<13} {'score':>5} "
        + (f"{'stab':>4} " if show_stability else "")
        + f"{'liq':>3} {'mov':>3} {'trn':>3} {'str':>3} {'nws':>3} {'qlt':>3} "
        f"{'last':>12} {'vol%':>6} {'acf':>6} {'news%':>5} {'status':>6}"
    )
    lines = [header, "-" * len(header)]
    for position, rank in enumerate(ranks, start=1):
        score = rank.score
        features = rank.features
        stability = rank.stability
        std = stability.std if stability is not None else float("nan")
        stability_cell = f"{_stability(std):>4} " if show_stability else ""
        lines.append(
            f"{position:>3} {rank.label:<13} {score.total:>5.1f} "
            + stability_cell
            + f"{_component(score.liquidity):>3} {_component(score.movement):>3} "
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
    if spec.profile is not None:
        lines.append(f"profile: {spec.profile}")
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
    if shortlist is not None:
        labels = ", ".join(shortlist.labels) if shortlist.labels else "(none)"
        detail = f"shortlist ({len(shortlist.labels)})"
        if shortlist.max_correlation is not None:
            detail += f" [max |corr| {shortlist.max_correlation:.2f}]"
        lines.append(f"{detail}: {labels}")
        for exclusion in shortlist.excluded:
            lines.append(
                f"  diversify skip {exclusion.label}: |corr|={abs(exclusion.correlation):.2f} "
                f"with {exclusion.correlated_with}"
            )
    lines.append("")
    lines.append(
        "score is a ranking heuristic over the trailing lookback, not a forecast "
        "and not a trade recommendation."
    )
    return "\n".join(lines)


def _floor(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"${value / 1_000:.0f}k"
    return f"${value:.0f}"


def _correlation(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def profiles_table(profiles: Sequence[ScanProfile]) -> str:
    """List the defined scanner profiles: knobs plus one-line purpose."""
    header = (
        f"{'profile':<16} {'strategy':<15} {'lb':>4} {'min':>4} {'win':>3} "
        f"{'floor':>6} {'stale':>5} {'short':>5} {'corr':>4}  weights liq/mov/trn/str/nws/qlt"
    )
    lines = [header, "-" * len(header)]
    for profile in profiles:
        weights = profile.weights
        weight_cell = "/".join(
            f"{getattr(weights, name):.2f}"
            for name in ("liquidity", "movement", "trend", "structure", "news", "quality")
        )
        lines.append(
            f"{profile.name:<16} {profile.strategy:<15} {profile.lookback:>4} "
            f"{profile.min_bars:>4} {profile.windows:>3} {_floor(profile.min_dollar_volume):>6} "
            f"{profile.max_stale or '-':>5} "
            f"{str(profile.shortlist) if profile.shortlist is not None else '-':>5} "
            f"{_correlation(profile.max_correlation):>4}  "
            f"{weight_cell}"
        )
        lines.append(f"  {profile.description}")
    return "\n".join(lines)


def suite_table(suite: ScannerSuiteResult) -> str:
    """One row per scanner profile; failed profiles show the error instead."""
    header = (
        f"{'profile':<16} {'strategy':<15} {'ok':>2} {'scanned':>7} {'eligible':>8} "
        f"{'top':<13} {'score':>5} {'short':>5} {'errors':>6}"
    )
    lines = [header, "-" * len(header)]
    for entry in suite.profiles:
        if entry.result is None:
            lines.append(
                f"{entry.profile:<16} {entry.strategy:<15} {'no':>2} "
                f"{'-':>7} {'-':>8} {'-':<13} {'-':>5} {'-':>5} "
                f"error: {entry.error or 'scan failed'}"
            )
            continue
        result = entry.result
        top = result.best
        top_label = top.label if top is not None else "-"
        top_score = f"{top.score.total:.1f}" if top is not None else "-"
        lines.append(
            f"{entry.profile:<16} {entry.strategy:<15} {'yes':>2} "
            f"{len(result.ranks):>7} {len(result.eligible):>8} {top_label:<13} {top_score:>5} "
            f"{len(result.shortlist.labels):>5} {len(result.errors):>6}"
        )
        for rank in result.ranks:
            if not rank.eligible:
                lines.append(f"  skip {rank.label}: {'; '.join(rank.reasons)}")
    lines.append("")
    lines.append(
        f"profiles: {len(suite.profiles)}  failed: {len(suite.failed)}  run: {suite.out_dir}"
    )
    lines.append(
        "score is a ranking heuristic over the trailing lookback, not a forecast "
        "and not a trade recommendation."
    )
    return "\n".join(lines)


__all__ = ["profiles_table", "scan_table", "suite_table"]
