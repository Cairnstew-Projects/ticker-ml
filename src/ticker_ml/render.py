"""Plain-text presentation for humans. No pandas or torch imports."""

from __future__ import annotations

from collections.abc import Sequence

from .metrics import Metrics


def _num(value: float, digits: int = 5) -> str:
    if value != value:  # NaN
        return "   n/a"
    return f"{value:.{digits}f}"


def metrics_block(metrics: Metrics) -> str:
    """A short multi-line summary of one split."""
    return "\n".join(
        [
            f"  n={metrics.n}  MAE={_num(metrics.mae)}  RMSE={_num(metrics.rmse)}",
            f"  MAPE={_num(metrics.mape, 3)}%  sMAPE={_num(metrics.smape, 3)}%",
            f"  naive MAE={_num(metrics.naive_mae)}  skill={_num(metrics.skill_score, 3)}",
            f"  direction={_num(metrics.direction_accuracy * 100.0, 2)}%",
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
            f"{name:<8} {_num(metrics.mae):>10} {_num(metrics.rmse):>10} "
            f"{_num(metrics.mape, 3):>9} {_num(metrics.smape, 3):>9} "
            f"{_num(metrics.skill_score, 3):>7} "
            f"{_num(metrics.direction_accuracy * 100.0, 2):>7}"
        )
    return "\n".join(lines)
