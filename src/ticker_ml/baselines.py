"""Simple reference baselines fitted on a training split only.

Persistence (``last_observed``) is the mandatory baseline in every metric. These
additional baselines answer whether a trained model adds anything beyond a
trivial statistical rule:

- ``drift``: persistence plus the mean training change;
- ``mean``: the training target mean;
- ``ar1``: an OLS fit of the target on the last observed value;
- ``linear``: a ridge regression on the last bar's causal input features plus
  the last observed anchor (a HAR-style linear comparator for volatility
  targets, and a persistence-anchored linear correction for price targets).

Every forecast is in raw target units and fitted on the training split only, so
they share the model's leakage boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data.windows import Split
from .metrics import BaselineSkills, skill_vs_naive


@dataclass(frozen=True, slots=True)
class BaselineParams:
    """Parameters fitted on the training split by :func:`fit_baselines`."""

    mean: float
    drift: float
    ar1_intercept: float
    ar1_slope: float
    linear_mean: np.ndarray
    linear_std: np.ndarray
    linear_weights: np.ndarray
    linear_intercept: float


@dataclass(frozen=True, slots=True)
class BaselineForecasts:
    """Test-split forecasts in raw target units for each reference rule."""

    drift: np.ndarray
    mean: np.ndarray
    ar1: np.ndarray
    linear: np.ndarray


def _last_step(split: Split) -> np.ndarray:
    values = np.asarray(split.X, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] < 1:
        raise ValueError("split X must be (samples, window, features)")
    return values[:, -1, :]


def _linear_design(split: Split) -> np.ndarray:
    anchors = np.asarray(split.last_observed, dtype=np.float64).reshape(-1, 1)
    return np.column_stack([_last_step(split), anchors])


def fit_baselines(train: Split) -> BaselineParams:
    """Fit the baseline parameters on the training split."""
    anchors = np.asarray(train.last_observed, dtype=np.float64).reshape(-1)
    targets = np.asarray(train.y, dtype=np.float64).reshape(-1)
    if targets.size == 0:
        raise ValueError("cannot fit baselines on an empty training split")
    mean_target = float(np.mean(targets))
    drift = float(np.mean(targets - anchors))
    anchor_mean = float(np.mean(anchors))
    anchor_var = float(np.var(anchors))
    if anchor_var <= 1e-12:
        ar1_slope = 0.0
        ar1_intercept = mean_target
    else:
        covariance = float(np.mean((anchors - anchor_mean) * (targets - np.mean(targets))))
        ar1_slope = covariance / anchor_var
        ar1_intercept = float(np.mean(targets) - ar1_slope * anchor_mean)

    last = _linear_design(train)
    feature_mean = last.mean(axis=0)
    feature_std = last.std(axis=0)
    feature_std = np.where(feature_std < 1e-12, 1.0, feature_std)
    standardized = (last - feature_mean) / feature_std
    design = np.column_stack([np.ones(targets.size), standardized])
    gram = design.T @ design
    alpha = 1e-3 * float(targets.size)
    gram[1:, 1:] += alpha * np.eye(standardized.shape[1])
    coefficients = np.linalg.solve(gram, design.T @ targets)
    return BaselineParams(
        mean=mean_target,
        drift=drift,
        ar1_intercept=ar1_intercept,
        ar1_slope=ar1_slope,
        linear_mean=feature_mean,
        linear_std=feature_std,
        linear_weights=np.asarray(coefficients[1:], dtype=np.float64),
        linear_intercept=float(coefficients[0]),
    )


def predict_baselines(params: BaselineParams, split: Split) -> BaselineForecasts:
    """Apply fitted baseline parameters to a split's last-observed anchors."""
    anchors = np.asarray(split.last_observed, dtype=np.float64).reshape(-1)
    drift = anchors + params.drift
    mean = np.full(anchors.shape, params.mean, dtype=np.float64)
    ar1 = params.ar1_intercept + params.ar1_slope * anchors
    last = _linear_design(split)
    standardized = (last - params.linear_mean) / params.linear_std
    linear = params.linear_intercept + standardized @ params.linear_weights
    return BaselineForecasts(
        drift=drift,
        mean=mean,
        ar1=ar1,
        linear=linear,
    )


def score_baselines(train: Split, test: Split) -> BaselineSkills:
    """Fit the reference rules on ``train`` and score their MAE skill on ``test``."""
    forecasts = predict_baselines(fit_baselines(train), test)
    return BaselineSkills(
        drift_skill=skill_vs_naive(test.y, forecasts.drift, test.last_observed),
        mean_skill=skill_vs_naive(test.y, forecasts.mean, test.last_observed),
        ar1_skill=skill_vs_naive(test.y, forecasts.ar1, test.last_observed),
        linear_skill=skill_vs_naive(test.y, forecasts.linear, test.last_observed),
    )
