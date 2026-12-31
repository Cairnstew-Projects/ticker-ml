"""Plain-text presentation for humans. No pandas or torch imports."""

from __future__ import annotations

from collections.abc import Sequence

from .metrics import BaselineSkills, Metrics


def fmt_number(value: float, digits: int = 5) -> str:
    if value != value:  # NaN
        return "   n/a"
    return f"{value:.{digits}f}"


def _count_suffix(count: int | None) -> str:
    return "" if count is None else f" (n={count})"


def metrics_block(metrics: Metrics) -> str:
    """A short multi-line summary of one split."""
    return "\n".join(
        [
            f"  n={metrics.n}  MAE={fmt_number(metrics.mae)}  RMSE={fmt_number(metrics.rmse)}",
            f"  MAPE={fmt_number(metrics.mape, 3)}%{_count_suffix(metrics.mape_n)}  "
            f"sMAPE={fmt_number(metrics.smape, 3)}%{_count_suffix(metrics.smape_n)}",
            f"  naive MAE={fmt_number(metrics.naive_mae)}  "
            f"skill={fmt_number(metrics.skill_score, 3)}",
            f"  naive RMSE={fmt_number(metrics.naive_rmse)}  "
            f"skill RMSE={fmt_number(metrics.skill_rmse, 3)}",
            f"  naive sMAPE={fmt_number(metrics.naive_smape, 3)}%  "
            f"skill sMAPE={fmt_number(metrics.skill_smape, 3)}",
            f"  direction={fmt_number(metrics.direction_accuracy * 100.0, 2)}%"
            f"{_count_suffix(metrics.direction_n)}",
        ]
    )


def baselines_line(skills: BaselineSkills) -> str:
    """One-line MAE skill of the reference baselines relative to persistence."""
    return (
        f"  drift={fmt_number(skills.drift_skill, 3)}  "
        f"mean={fmt_number(skills.mean_skill, 3)}  "
        f"ar1={fmt_number(skills.ar1_skill, 3)}  "
        f"linear={fmt_number(skills.linear_skill, 3)}"
    )


def comparison_table(rows: Sequence[tuple[str, Metrics]]) -> str:
    """The Week 9 comparison table: model and naive baseline vs errors/skill."""
    if not rows:
        return "(no results)"
    header = (
        f"{'model':<8} {'MAE':>10} {'RMSE':>10} {'MAPE %':>9} "
        f"{'sMAPE %':>9} {'skill':>7} {'skillRMSE':>9} {'dir %':>7}"
    )
    lines = [header, "-" * len(header)]
    baseline = rows[0][1]
    lines.append(
        f"{'naive':<8} {fmt_number(baseline.naive_mae):>10} "
        f"{fmt_number(baseline.naive_rmse):>10} "
        f"{fmt_number(baseline.naive_mape, 3):>9} "
        f"{fmt_number(baseline.naive_smape, 3):>9} "
        f"{fmt_number(0.0, 3):>7} {'   n/a':>9} {'   n/a':>7}"
    )
    for name, metrics in rows:
        lines.append(
            f"{name:<8} {fmt_number(metrics.mae):>10} {fmt_number(metrics.rmse):>10} "
            f"{fmt_number(metrics.mape, 3):>9} {fmt_number(metrics.smape, 3):>9} "
            f"{fmt_number(metrics.skill_score, 3):>7} "
            f"{fmt_number(metrics.skill_rmse, 3):>9} "
            f"{fmt_number(metrics.direction_accuracy * 100.0, 2):>7}"
        )
    return "\n".join(lines)


__all__ = ["baselines_line", "comparison_table", "fmt_number", "metrics_block"]
