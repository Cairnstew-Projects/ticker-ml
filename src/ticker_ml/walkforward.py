"""Walk-forward evaluation with contiguous folds and a purge gap.

One chronological split cannot tell a forecast from a lucky regime. Walk-forward
scores the same model on several contiguous test folds; each fold gets its own
training and validation slice, its own normaliser fitted on that training slice
only, and a purge gap of ``window + horizon`` bars between segments so no
window or target overlaps the next segment.

The model is retrained from scratch per fold and seed. Aggregates report the
distribution across folds, not a single headline number.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from .baselines import fit_baselines, predict_baselines
from .config import utc_stamp
from .data.windows import WindowedData, WindowSpec, make_split, validate_frame
from .errors import DataContractError
from .evaluate import load_checkpoint, predict_split
from .metrics import (
    BaselineSkills,
    Metrics,
    MoveRegimeSkill,
    move_regime_skill,
    skill_vs_naive,
)
from .render import fmt_number
from .train import TrainConfig, train

BOOTSTRAP_ITERATIONS = 2000


@dataclass(frozen=True, slots=True)
class WalkForwardSpec:
    """How the series is carved into walk-forward folds.

    ``train_bars`` fixes a rolling training window; ``None`` expands from the
    start of the series. ``purge_bars`` defaults to ``window + horizon`` bars.
    """

    folds: int = 4
    val_bars: int = 500
    min_train_bars: int = 2000
    train_bars: int | None = None
    purge_bars: int | None = None

    def __post_init__(self) -> None:
        if self.folds < 1:
            raise ValueError("folds must be at least 1")
        if self.val_bars < 1:
            raise ValueError("val_bars must be at least 1")
        if self.min_train_bars < 1:
            raise ValueError("min_train_bars must be at least 1")
        if self.train_bars is not None and self.train_bars < 1:
            raise ValueError("train_bars must be positive when set")
        if self.purge_bars is not None and self.purge_bars < 0:
            raise ValueError("purge_bars must be non-negative when set")

    def purge_for(self, window_spec: WindowSpec) -> int:
        if self.purge_bars is not None:
            return self.purge_bars
        return window_spec.window + window_spec.horizon


@dataclass(frozen=True, slots=True)
class FoldBounds:
    """Half-open row ranges into the sorted aligned frame."""

    index: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


def fold_bounds(
    row_count: int,
    window_spec: WindowSpec,
    wf_spec: WalkForwardSpec,
) -> tuple[FoldBounds, ...]:
    """Compute contiguous fold boundaries with purge gaps between segments."""
    needed = window_spec.window + window_spec.horizon
    purge = wf_spec.purge_for(window_spec)
    min_train = max(wf_spec.min_train_bars, needed)
    if wf_spec.val_bars < needed:
        raise ValueError(f"val_bars must be at least window + horizon ({needed})")

    earliest_test = min_train + purge + wf_spec.val_bars + purge
    if row_count <= earliest_test:
        raise DataContractError(
            f"not enough bars for {wf_spec.folds} walk-forward fold(s): have {row_count}, "
            f"need more than {earliest_test} (min_train_bars={wf_spec.min_train_bars}, "
            f"val_bars={wf_spec.val_bars}, purge={purge}) — fetch a longer history or "
            "shrink the fold settings"
        )

    tail = row_count - earliest_test
    if tail < wf_spec.folds * needed:
        raise DataContractError(
            f"test tail has {tail} bar(s) for {wf_spec.folds} fold(s); each fold needs at "
            f"least {needed} bars (window={window_spec.window}, horizon={window_spec.horizon}) "
            "— fetch more history, reduce folds, or shrink val_bars"
        )

    base, extra = divmod(tail, wf_spec.folds)
    bounds: list[FoldBounds] = []
    cursor = earliest_test
    for index in range(wf_spec.folds):
        test_start = cursor
        test_end = test_start + base + (1 if index < extra else 0)
        cursor = test_end
        val_end = test_start - purge
        val_start = val_end - wf_spec.val_bars
        train_end = val_start - purge
        train_start = 0 if wf_spec.train_bars is None else max(0, train_end - wf_spec.train_bars)
        if train_end - train_start < min_train:
            raise DataContractError(
                f"fold {index} has {train_end - train_start} training bars; need at least "
                f"{min_train} — raise min_train_bars/train_bars or shrink val_bars"
            )
        bounds.append(
            FoldBounds(
                index=index,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return tuple(bounds)


def _fold_data(
    ordered: pd.DataFrame,
    window_spec: WindowSpec,
    bounds: FoldBounds,
) -> WindowedData:
    train_split = make_split(
        ordered.iloc[bounds.train_start : bounds.train_end],
        window_spec,
        f"fold{bounds.index}-train",
    )
    val_split = make_split(
        ordered.iloc[bounds.val_start : bounds.val_end],
        window_spec,
        f"fold{bounds.index}-val",
    )
    test_split = make_split(
        ordered.iloc[bounds.test_start : bounds.test_end],
        window_spec,
        f"fold{bounds.index}-test",
    )
    return WindowedData(
        spec=window_spec,
        feature_names=tuple(window_spec.features),
        train=train_split,
        val=val_split,
        test=test_split,
        frame=ordered,
    )


@dataclass(frozen=True, slots=True)
class FoldResult:
    fold: int
    seed: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_bars: int
    val_bars: int
    test_bars: int
    metrics: Metrics
    regimes: MoveRegimeSkill
    baselines: BaselineSkills
    run_dir: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold": self.fold,
            "seed": self.seed,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "val_start": self.val_start.isoformat(),
            "val_end": self.val_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
            "train_bars": self.train_bars,
            "val_bars": self.val_bars,
            "test_bars": self.test_bars,
            "metrics": self.metrics.to_dict(),
            "regimes": self.regimes.to_dict(),
            "baselines": self.baselines.to_dict(),
            "run_dir": str(self.run_dir),
        }


@dataclass(frozen=True, slots=True)
class WalkForwardSummary:
    folds: int
    seeds: int
    runs: int
    median_skill: float
    median_skill_rmse: float
    mean_skill_rmse: float
    min_skill_rmse: float
    max_skill_rmse: float
    beat_rate_rmse: float
    median_skill_smape: float
    mean_skill_smape: float
    min_skill_smape: float
    max_skill_smape: float
    beat_rate_smape: float
    mean_skill: float
    min_skill: float
    max_skill: float
    std_skill: float
    beat_rate: float
    ci95_skill_low: float
    ci95_skill_high: float
    ci95_skill_rmse_low: float
    ci95_skill_rmse_high: float
    median_small_move_skill: float
    median_large_move_skill: float
    median_baseline_drift_skill: float
    median_baseline_mean_skill: float
    median_baseline_ar1_skill: float
    median_baseline_linear_skill: float
    model_beats_ar1: float
    model_beats_linear: float
    median_mae: float
    median_rmse: float
    median_naive_rmse: float
    median_mape: float
    median_smape: float
    median_naive_smape: float
    median_direction: float

    @property
    def rmse_beat_rate(self) -> float:
        return self.beat_rate_rmse

    def to_dict(self) -> dict[str, Any]:
        return {
            "folds": self.folds,
            "seeds": self.seeds,
            "runs": self.runs,
            "median_skill": self.median_skill,
            "median_skill_rmse": self.median_skill_rmse,
            "mean_skill_rmse": self.mean_skill_rmse,
            "min_skill_rmse": self.min_skill_rmse,
            "max_skill_rmse": self.max_skill_rmse,
            "beat_rate_rmse": self.beat_rate_rmse,
            "median_skill_smape": self.median_skill_smape,
            "mean_skill_smape": self.mean_skill_smape,
            "min_skill_smape": self.min_skill_smape,
            "max_skill_smape": self.max_skill_smape,
            "beat_rate_smape": self.beat_rate_smape,
            "mean_skill": self.mean_skill,
            "min_skill": self.min_skill,
            "max_skill": self.max_skill,
            "std_skill": self.std_skill,
            "beat_rate": self.beat_rate,
            "ci95_skill_low": self.ci95_skill_low,
            "ci95_skill_high": self.ci95_skill_high,
            "ci95_skill_rmse_low": self.ci95_skill_rmse_low,
            "ci95_skill_rmse_high": self.ci95_skill_rmse_high,
            "median_small_move_skill": self.median_small_move_skill,
            "median_large_move_skill": self.median_large_move_skill,
            "median_baseline_drift_skill": self.median_baseline_drift_skill,
            "median_baseline_mean_skill": self.median_baseline_mean_skill,
            "median_baseline_ar1_skill": self.median_baseline_ar1_skill,
            "median_baseline_linear_skill": self.median_baseline_linear_skill,
            "model_beats_ar1": self.model_beats_ar1,
            "model_beats_linear": self.model_beats_linear,
            "median_mae": self.median_mae,
            "median_rmse": self.median_rmse,
            "median_naive_rmse": self.median_naive_rmse,
            "median_mape": self.median_mape,
            "median_smape": self.median_smape,
            "median_naive_smape": self.median_naive_smape,
            "median_direction": self.median_direction,
        }


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    wf_spec: WalkForwardSpec
    window_spec: WindowSpec
    config: TrainConfig
    results: tuple[FoldResult, ...]
    summary: WalkForwardSummary
    out_dir: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "walk_forward": {
                "folds": self.wf_spec.folds,
                "val_bars": self.wf_spec.val_bars,
                "min_train_bars": self.wf_spec.min_train_bars,
                "train_bars": self.wf_spec.train_bars,
                "purge_bars": self.wf_spec.purge_for(self.window_spec),
            },
            "spec": self.window_spec.to_dict(),
            "config": self.config.to_dict(),
            "summary": self.summary.to_dict(),
            "results": [result.to_dict() for result in self.results],
            "out_dir": str(self.out_dir),
        }


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    iterations: int = BOOTSTRAP_ITERATIONS,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of the finite per-run values.

    This is a distribution across fold/seed runs, not across bars; with only a
    handful of runs the interval is necessarily wide and should be read as a
    noise check rather than a formal significance test.
    """
    finite = values[np.isfinite(values)]
    if not finite.size:
        return float("nan"), float("nan")
    if finite.size == 1:
        return float(finite[0]), float(finite[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, finite.size, size=(iterations, finite.size))
    means = finite[indices].mean(axis=1)
    return (
        float(np.quantile(means, alpha / 2.0)),
        float(np.quantile(means, 1.0 - alpha / 2.0)),
    )


def _summary(
    results: tuple[FoldResult, ...],
    wf_spec: WalkForwardSpec,
    seeds: tuple[int, ...],
) -> WalkForwardSummary:
    skills = np.array([r.metrics.skill_score for r in results], dtype=np.float64)
    skills_rmse = np.array([r.metrics.skill_rmse for r in results], dtype=np.float64)
    skills_smape = np.array([r.metrics.skill_smape for r in results], dtype=np.float64)
    mae = np.array([r.metrics.mae for r in results], dtype=np.float64)
    rmse = np.array([r.metrics.rmse for r in results], dtype=np.float64)
    naive_rmse = np.array([r.metrics.naive_rmse for r in results], dtype=np.float64)
    mape = np.array([r.metrics.mape for r in results], dtype=np.float64)
    smape = np.array([r.metrics.smape for r in results], dtype=np.float64)
    naive_smape = np.array([r.metrics.naive_smape for r in results], dtype=np.float64)
    direction = np.array([r.metrics.direction_accuracy for r in results], dtype=np.float64)
    small_skills = np.array([r.regimes.small_skill for r in results], dtype=np.float64)
    large_skills = np.array([r.regimes.large_skill for r in results], dtype=np.float64)
    drift_skills = np.array([r.baselines.drift_skill for r in results], dtype=np.float64)
    mean_skills = np.array([r.baselines.mean_skill for r in results], dtype=np.float64)
    ar1_skills = np.array([r.baselines.ar1_skill for r in results], dtype=np.float64)
    linear_skills = np.array([r.baselines.linear_skill for r in results], dtype=np.float64)

    finite_skills = skills[np.isfinite(skills)]
    ci95_skill_low, ci95_skill_high = _bootstrap_mean_ci(skills)
    ci95_skill_rmse_low, ci95_skill_rmse_high = _bootstrap_mean_ci(skills_rmse)

    def _beat_rate_vs(baseline: np.ndarray) -> float:
        paired = np.isfinite(skills) & np.isfinite(baseline)
        return float(np.mean(skills[paired] > baseline[paired])) if paired.any() else float("nan")

    model_beats_ar1 = _beat_rate_vs(ar1_skills)
    model_beats_linear = _beat_rate_vs(linear_skills)

    def _median(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.median(finite)) if finite.size else float("nan")

    def _mean(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.mean(finite)) if finite.size else float("nan")

    def _min(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.min(finite)) if finite.size else float("nan")

    def _max(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.max(finite)) if finite.size else float("nan")

    def _beat_rate(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.mean(finite > 0.0)) if finite.size else float("nan")

    return WalkForwardSummary(
        folds=wf_spec.folds,
        seeds=len(seeds),
        runs=len(results),
        median_skill=_median(skills),
        median_skill_rmse=_median(skills_rmse),
        mean_skill_rmse=_mean(skills_rmse),
        min_skill_rmse=_min(skills_rmse),
        max_skill_rmse=_max(skills_rmse),
        beat_rate_rmse=_beat_rate(skills_rmse),
        median_skill_smape=_median(skills_smape),
        mean_skill_smape=_mean(skills_smape),
        min_skill_smape=_min(skills_smape),
        max_skill_smape=_max(skills_smape),
        beat_rate_smape=_beat_rate(skills_smape),
        mean_skill=float(np.mean(finite_skills)) if finite_skills.size else float("nan"),
        min_skill=float(np.min(finite_skills)) if finite_skills.size else float("nan"),
        max_skill=float(np.max(finite_skills)) if finite_skills.size else float("nan"),
        std_skill=float(np.std(finite_skills)) if finite_skills.size else float("nan"),
        beat_rate=float(np.mean(finite_skills > 0.0)) if finite_skills.size else float("nan"),
        ci95_skill_low=ci95_skill_low,
        ci95_skill_high=ci95_skill_high,
        ci95_skill_rmse_low=ci95_skill_rmse_low,
        ci95_skill_rmse_high=ci95_skill_rmse_high,
        median_small_move_skill=_median(small_skills),
        median_large_move_skill=_median(large_skills),
        median_baseline_drift_skill=_median(drift_skills),
        median_baseline_mean_skill=_median(mean_skills),
        median_baseline_ar1_skill=_median(ar1_skills),
        median_baseline_linear_skill=_median(linear_skills),
        model_beats_ar1=model_beats_ar1,
        model_beats_linear=model_beats_linear,
        median_mae=_median(mae),
        median_rmse=_median(rmse),
        median_naive_rmse=_median(naive_rmse),
        median_mape=_median(mape),
        median_smape=_median(smape),
        median_naive_smape=_median(naive_smape),
        median_direction=_median(direction),
    )


def walk_forward(
    frame: pd.DataFrame,
    window_spec: WindowSpec,
    config: TrainConfig,
    *,
    wf_spec: WalkForwardSpec | None = None,
    seeds: tuple[int, ...] = (42,),
    out_dir: str | Path | None = None,
) -> WalkForwardResult:
    """Train and score ``config.model`` on contiguous walk-forward folds."""
    wf_spec = wf_spec or WalkForwardSpec()
    if not seeds:
        raise ValueError("at least one seed is required")
    ordered = validate_frame(frame, window_spec)
    bounds = fold_bounds(len(ordered), window_spec, wf_spec)

    root = (
        Path(out_dir)
        if out_dir is not None
        else Path("runs") / f"walkforward-{utc_stamp()}" / config.model
    )
    root.mkdir(parents=True, exist_ok=True)

    results: list[FoldResult] = []
    index = ordered.index
    for bound in bounds:
        data = _fold_data(ordered, window_spec, bound)
        baseline_params = fit_baselines(data.train)
        baseline_forecasts = predict_baselines(baseline_params, data.test)
        baseline_skills = BaselineSkills(
            drift_skill=skill_vs_naive(
                data.test.y, baseline_forecasts.drift, data.test.last_observed
            ),
            mean_skill=skill_vs_naive(
                data.test.y, baseline_forecasts.mean, data.test.last_observed
            ),
            ar1_skill=skill_vs_naive(data.test.y, baseline_forecasts.ar1, data.test.last_observed),
            linear_skill=skill_vs_naive(
                data.test.y, baseline_forecasts.linear, data.test.last_observed
            ),
        )
        for seed in seeds:
            run_dir = root / f"fold-{bound.index}-seed-{seed}"
            run = train(data, replace(config, seed=seed), run_dir)
            predictions = predict_split(load_checkpoint(run_dir), data.test)
            regimes = move_regime_skill(
                predictions["actual"].to_numpy(),
                predictions["predicted"].to_numpy(),
                predictions["naive"].to_numpy(),
            )
            results.append(
                FoldResult(
                    fold=bound.index,
                    seed=seed,
                    train_start=cast(pd.Timestamp, index[bound.train_start]),
                    train_end=cast(pd.Timestamp, index[bound.train_end - 1]),
                    val_start=cast(pd.Timestamp, index[bound.val_start]),
                    val_end=cast(pd.Timestamp, index[bound.val_end - 1]),
                    test_start=cast(pd.Timestamp, index[bound.test_start]),
                    test_end=cast(pd.Timestamp, index[bound.test_end - 1]),
                    train_bars=bound.train_end - bound.train_start,
                    val_bars=bound.val_end - bound.val_start,
                    test_bars=bound.test_end - bound.test_start,
                    metrics=run.metrics["test"],
                    regimes=regimes,
                    baselines=baseline_skills,
                    run_dir=run_dir,
                )
            )

    frozen = tuple(results)
    result = WalkForwardResult(
        wf_spec=wf_spec,
        window_spec=window_spec,
        config=config,
        results=frozen,
        summary=_summary(frozen, wf_spec, tuple(seeds)),
        out_dir=root,
    )
    (root / "walkforward.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    return result


def walkforward_table(result: WalkForwardResult) -> str:
    """Per-fold rows plus the aggregate distribution."""
    header = (
        f"{'fold':>4} {'seed':>5} {'test range':<25} {'n':>5} "
        f"{'MAE':>9} {'naive':>9} {'RMSE':>9} {'naiveRMSE':>9} "
        f"{'skill':>7} {'skillRMSE':>9} {'dir %':>7}"
    )
    lines = [
        f"walk-forward: {result.config.model}  folds={result.wf_spec.folds}  "
        f"seeds={result.summary.seeds}  target_mode={result.window_spec.target_mode}",
        header,
        "-" * len(header),
    ]
    for row in result.results:
        span = (
            f"{row.test_start.strftime('%Y-%m-%d %H:%M')}.."
            f"{row.test_end.strftime('%Y-%m-%d %H:%M')}"
        )
        lines.append(
            f"{row.fold:>4} {row.seed:>5} {span:<25} {row.metrics.n:>5} "
            f"{fmt_number(row.metrics.mae, 2):>9} {fmt_number(row.metrics.naive_mae, 2):>9} "
            f"{fmt_number(row.metrics.rmse, 2):>9} "
            f"{fmt_number(row.metrics.naive_rmse, 2):>9} "
            f"{fmt_number(row.metrics.skill_score, 3):>7} "
            f"{fmt_number(row.metrics.skill_rmse, 3):>9} "
            f"{fmt_number(row.metrics.direction_accuracy * 100.0, 2):>7}"
        )
    summary = result.summary
    lines.extend(
        [
            "",
            f"median skill={fmt_number(summary.median_skill, 3)}  "
            f"median skillRMSE={fmt_number(summary.median_skill_rmse, 3)}  "
            f"mean skill={fmt_number(summary.mean_skill, 3)}  "
            f"mean skillRMSE={fmt_number(summary.mean_skill_rmse, 3)}  "
            f"range=[{fmt_number(summary.min_skill, 3)}, "
            f"{fmt_number(summary.max_skill, 3)}]  "
            f"rmse range=[{fmt_number(summary.min_skill_rmse, 3)}, "
            f"{fmt_number(summary.max_skill_rmse, 3)}]  "
            f"std={fmt_number(summary.std_skill, 3)}",
            f"median RMSE={fmt_number(summary.median_rmse, 2)}  "
            f"naive RMSE={fmt_number(summary.median_naive_rmse, 2)}  "
            f"median skillSMAPE={fmt_number(summary.median_skill_smape, 3)}",
            f"folds beating naive={fmt_number(summary.beat_rate * 100.0, 1)}%  "
            f"folds beating naive RMSE={fmt_number(summary.beat_rate_rmse * 100.0, 1)}%  "
            f"folds beating naive sMAPE={fmt_number(summary.beat_rate_smape * 100.0, 1)}%  "
            f"median direction={fmt_number(summary.median_direction * 100.0, 2)}%",
            f"skill 95% bootstrap CI=[{fmt_number(summary.ci95_skill_low, 3)}, "
            f"{fmt_number(summary.ci95_skill_high, 3)}]  "
            f"skillRMSE 95% CI=[{fmt_number(summary.ci95_skill_rmse_low, 3)}, "
            f"{fmt_number(summary.ci95_skill_rmse_high, 3)}]",
            f"median skill by move size: small={fmt_number(summary.median_small_move_skill, 3)}  "
            f"large={fmt_number(summary.median_large_move_skill, 3)}",
            f"baseline median skill: drift={fmt_number(summary.median_baseline_drift_skill, 3)}  "
            f"mean={fmt_number(summary.median_baseline_mean_skill, 3)}  "
            f"ar1={fmt_number(summary.median_baseline_ar1_skill, 3)}  "
            f"linear={fmt_number(summary.median_baseline_linear_skill, 3)}  "
            f"model beats AR1={fmt_number(summary.model_beats_ar1 * 100.0, 1)}%  "
            f"beats linear={fmt_number(summary.model_beats_linear * 100.0, 1)}%",
            "skill > 0 beats persistence; <= 0 does not.",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "FoldBounds",
    "FoldResult",
    "WalkForwardResult",
    "WalkForwardSpec",
    "WalkForwardSummary",
    "fold_bounds",
    "walk_forward",
    "walkforward_table",
]
