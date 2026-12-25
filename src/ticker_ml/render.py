"""Plain-text presentation for humans. No pandas or torch imports."""

from __future__ import annotations

from collections.abc import Sequence

from .metrics import Metrics


def fmt_number(value: float, digits: int = 5) -> str:
    if value != value:  # NaN
        return "   n/a"
    return f"{value:.{digits}f}"


def metrics_block(metrics: Metrics) -> str:
    """A short multi-line summary of one split."""
    return "\n".join(
        [
            f"  n={metrics.n}  MAE={fmt_number(metrics.mae)}  RMSE={fmt_number(metrics.rmse)}",
            f"  MAPE={fmt_number(metrics.mape, 3)}%  sMAPE={fmt_number(metrics.smape, 3)}%",
            f"  naive MAE={fmt_number(metrics.naive_mae)}  "
            f"skill={fmt_number(metrics.skill_score, 3)}",
            f"  naive RMSE={fmt_number(metrics.naive_rmse)}  "
            f"skill RMSE={fmt_number(metrics.skill_rmse, 3)}",
            f"  direction={fmt_number(metrics.direction_accuracy * 100.0, 2)}%",
        ]
    )


def comparison_table(rows: Sequence[tuple[str, Metrics]]) -> str:
    """The Week 9 comparison table: model vs MAE/RMSE/MAPE/skill."""
    if not rows:
        return "(no results)"
    header = (
        f"{'model':<8} {'MAE':>10} {'RMSE':>10} {'MAPE %':>9} "
        f"{'sMAPE %':>9} {'skill':>7} {'dir %':>7}"
    )
    lines = [header, "-" * len(header)]
    for name, metrics in rows:
        lines.append(
            f"{name:<8} {fmt_number(metrics.mae):>10} {fmt_number(metrics.rmse):>10} "
            f"{fmt_number(metrics.mape, 3):>9} {fmt_number(metrics.smape, 3):>9} "
            f"{fmt_number(metrics.skill_score, 3):>7} "
            f"{fmt_number(metrics.direction_accuracy * 100.0, 2):>7}"
        )
    return "\n".join(lines)


__all__ = ["comparison_table", "fmt_number", "metrics_block"]
