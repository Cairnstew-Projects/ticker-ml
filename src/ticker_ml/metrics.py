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


def mape(y_true: ArrayLike, y_pred: ArrayLike, *, eps: float = EPSILON) -> float:
    """Mean absolute percentage error, skipping true values at/near zero.

    The lecture's formula divides by ``y_true`` unconditionally, which explodes
    on a normalised series that crosses zero. Skipping those points is explicit
    rather than silently substituting a fabricated denominator.
    """
    true, pred = _arrays(y_true, y_pred)
    mask = np.abs(true) > eps
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100.0)


def smape(y_true: ArrayLike, y_pred: ArrayLike, *, eps: float = EPSILON) -> float:
    """Symmetric MAPE in percent, bounded to ``[0, 200]``."""
    true, pred = _arrays(y_true, y_pred)
    denominator = np.abs(true) + np.abs(pred)
    mask = denominator > eps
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Metrics:
        return cls(
            n=int(data["n"]),
            mae=float(data["mae"]),
            rmse=float(data["rmse"]),
            mape=float(data["mape"]),
            smape=float(data["smape"]),
            naive_mae=float(data["naive_mae"]),
            naive_mape=float(data["naive_mape"]),
            skill_score=float(data["skill_score"]),
            direction_accuracy=float(data["direction_accuracy"]),
            naive_rmse=float(data.get("naive_rmse", float("nan"))),
            skill_rmse=float(data.get("skill_rmse", float("nan"))),
            naive_smape=float(data.get("naive_smape", float("nan"))),
            skill_smape=float(data.get("skill_smape", float("nan"))),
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
    )
