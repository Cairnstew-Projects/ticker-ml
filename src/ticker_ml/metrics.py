"""Regression metrics that stay honest about what a forecast achieved.

A one-step crypto price forecast can look excellent on MAPE while adding
nothing: the price barely moves, so predicting "the last value" is already
close. Every evaluation therefore reports the naive persistence baseline and
the skill score relative to it. A model with ``skill <= 0`` has not beaten
"tomorrow equals today".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .serialization import json_safe

EPSILON = 1e-8


def _arrays(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch: y_true {true.shape} vs y_pred {pred.shape}")
    if true.size == 0:
        raise ValueError("cannot score an empty prediction")
    return true, pred


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    true, pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    true, pred = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def _mape_mask(true: np.ndarray, *, eps: float = EPSILON) -> np.ndarray:
    return np.abs(true) > eps


def _smape_mask(true: np.ndarray, pred: np.ndarray, *, eps: float = EPSILON) -> np.ndarray:
    return (np.abs(true) + np.abs(pred)) > eps


def mape(y_true: ArrayLike, y_pred: ArrayLike, *, eps: float = EPSILON) -> float:
    """Mean absolute percentage error, skipping true values at/near zero.

    The lecture's formula divides by ``y_true`` unconditionally, which explodes
    on a normalised series that crosses zero. Skipping those points is explicit
    rather than silently substituting a fabricated denominator.
    """
    true, pred = _arrays(y_true, y_pred)
    mask = _mape_mask(true, eps=eps)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100.0)


def smape(y_true: ArrayLike, y_pred: ArrayLike, *, eps: float = EPSILON) -> float:
    """Symmetric MAPE in percent, bounded to ``[0, 200]``."""
    true, pred = _arrays(y_true, y_pred)
    denominator = np.abs(true) + np.abs(pred)
    mask = _smape_mask(true, pred, eps=eps)
    if not mask.any():
        return float("nan")
    return float(np.mean(2.0 * np.abs(pred[mask] - true[mask]) / denominator[mask]) * 100.0)


@dataclass(frozen=True, slots=True)
class Metrics:
    n: int
    mae: float
    rmse: float
    mape: float
    smape: float
    naive_mae: float
    naive_mape: float
    skill_score: float
    direction_accuracy: float
    naive_rmse: float = float("nan")
    skill_rmse: float = float("nan")
    naive_smape: float = float("nan")
    skill_smape: float = float("nan")
    mape_n: int | None = None
    smape_n: int | None = None
    direction_n: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Metrics:
        def _load_float(value: Any) -> float:
            return float("nan") if value is None else float(value)

        def _optional_int(key: str) -> int | None:
            value = data.get(key)
            return None if value is None else int(value)

        return cls(
            n=int(data["n"]),
            mae=_load_float(data["mae"]),
            rmse=_load_float(data["rmse"]),
            mape=_load_float(data["mape"]),
            smape=_load_float(data["smape"]),
            naive_mae=_load_float(data["naive_mae"]),
            naive_mape=_load_float(data["naive_mape"]),
            skill_score=_load_float(data["skill_score"]),
            direction_accuracy=_load_float(data["direction_accuracy"]),
            naive_rmse=_load_float(data.get("naive_rmse", float("nan"))),
            skill_rmse=_load_float(data.get("skill_rmse", float("nan"))),
            naive_smape=_load_float(data.get("naive_smape", float("nan"))),
            skill_smape=_load_float(data.get("skill_smape", float("nan"))),
            mape_n=_optional_int("mape_n"),
            smape_n=_optional_int("smape_n"),
            direction_n=_optional_int("direction_n"),
        )


def evaluate(y_true: ArrayLike, y_pred: ArrayLike, last_observed: ArrayLike) -> Metrics:
    """Score predictions against the truth and the persistence baseline.

    ``last_observed`` is the value at the end of each input window: the naive
    forecast. ``skill_score`` is ``1 - model_mae / naive_mae``; ``skill_rmse``
    and ``skill_smape`` are the same ratio on RMSE and sMAPE. Positive means
    the model beat persistence.
    """
    true, pred = _arrays(y_true, y_pred)
    naive = np.asarray(last_observed, dtype=np.float64).reshape(-1)
    if naive.shape != true.shape:
        raise ValueError(f"shape mismatch: last_observed {naive.shape} vs y_true {true.shape}")

    naive_mae = mae(true, naive)
    naive_rmse = rmse(true, naive)
    naive_smape = smape(true, naive)
    skill = float("nan") if naive_mae <= EPSILON else 1.0 - mae(true, pred) / naive_mae
    skill_rmse = float("nan") if naive_rmse <= EPSILON else 1.0 - rmse(true, pred) / naive_rmse
    skill_smape = (
        float("nan")
        if not np.isfinite(naive_smape) or naive_smape <= EPSILON
        else 1.0 - smape(true, pred) / naive_smape
    )

    moved = np.abs(true - naive) > EPSILON
    if moved.any():
        actual_direction = np.sign(true[moved] - naive[moved])
        predicted_direction = np.sign(pred[moved] - naive[moved])
        direction = float(np.mean(actual_direction == predicted_direction))
    else:
        direction = float("nan")

    mape_n = int(_mape_mask(true).sum())
    smape_n = int(_smape_mask(true, pred).sum())
    direction_n = int(moved.sum())
    return Metrics(
        n=int(true.size),
        mae=mae(true, pred),
        rmse=rmse(true, pred),
        mape=mape(true, pred),
        smape=smape(true, pred),
        naive_mae=naive_mae,
        naive_mape=mape(true, naive),
        skill_score=skill,
        direction_accuracy=direction,
        naive_rmse=naive_rmse,
        skill_rmse=skill_rmse,
        naive_smape=naive_smape,
        skill_smape=skill_smape,
        mape_n=mape_n,
        smape_n=smape_n,
        direction_n=direction_n,
    )


def skill_vs_naive(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    last_observed: ArrayLike,
) -> float:
    """MAE skill relative to persistence, returning NaN for an empty baseline."""
    true, pred = _arrays(y_true, y_pred)
    naive = np.asarray(last_observed, dtype=np.float64).reshape(-1)
    if naive.shape != true.shape:
        raise ValueError(f"shape mismatch: last_observed {naive.shape} vs y_true {true.shape}")
    naive_mae = float(np.mean(np.abs(true - naive)))
    if naive_mae <= EPSILON:
        return float("nan")
    return 1.0 - float(np.mean(np.abs(true - pred))) / naive_mae


@dataclass(frozen=True, slots=True)
class BaselineSkills:
    """MAE skill of the simple reference baselines relative to persistence."""

    drift_skill: float
    mean_skill: float
    ar1_skill: float
    linear_skill: float

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineSkills:
        def _load_float(key: str) -> float:
            value = data[key]
            return float("nan") if value is None else float(value)

        return cls(
            drift_skill=_load_float("drift_skill"),
            mean_skill=_load_float("mean_skill"),
            ar1_skill=_load_float("ar1_skill"),
            linear_skill=_load_float("linear_skill"),
        )


@dataclass(frozen=True, slots=True)
class MoveRegimeSkill:
    """Skill split by actual move size (small vs large moves).

    The threshold is the ``quantile`` of ``|y_true - last_observed|``. The
    partition is descriptive — it uses realised moves to ask whether a model
    only fails on quiet bars or also misses large moves — never a model input.
    """

    threshold: float
    small_n: int
    large_n: int
    small_skill: float
    large_skill: float

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


def move_regime_skill(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    last_observed: ArrayLike,
    *,
    quantile: float = 0.5,
) -> MoveRegimeSkill:
    """Split samples into small/large actual moves and report MAE skill per group."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    true, pred = _arrays(y_true, y_pred)
    naive = np.asarray(last_observed, dtype=np.float64).reshape(-1)
    if naive.shape != true.shape:
        raise ValueError(f"shape mismatch: last_observed {naive.shape} vs y_true {true.shape}")
    moves = np.abs(true - naive)
    threshold = float(np.quantile(moves, quantile))
    small = moves <= threshold
    large = ~small

    def _skill(mask: np.ndarray) -> float:
        if not mask.any():
            return float("nan")
        naive_mae = float(np.mean(np.abs(true[mask] - naive[mask])))
        if naive_mae <= EPSILON:
            return float("nan")
        model_mae = float(np.mean(np.abs(true[mask] - pred[mask])))
        return 1.0 - model_mae / naive_mae

    return MoveRegimeSkill(
        threshold=threshold,
        small_n=int(small.sum()),
        large_n=int(large.sum()),
        small_skill=_skill(small),
        large_skill=_skill(large),
    )
