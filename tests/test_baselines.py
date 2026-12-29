from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ticker_ml.baselines import fit_baselines, predict_baselines, score_baselines
from ticker_ml.data.windows import Split
from ticker_ml.metrics import skill_vs_naive
from ticker_ml.pipelines import synthetic_dataset


def test_baseline_forecasts_have_test_length_and_follow_fit() -> None:
    data = synthetic_dataset(length=300, window=8)
    params = fit_baselines(data.train)
    forecasts = predict_baselines(params, data.test)

    assert params.drift == pytest.approx(float(np.mean(data.train.y - data.train.last_observed)))
    assert params.mean == pytest.approx(float(np.mean(data.train.y)))
    assert forecasts.drift.shape == data.test.y.shape
    assert forecasts.mean.shape == data.test.y.shape
    assert forecasts.ar1.shape == data.test.y.shape
    assert forecasts.linear.shape == data.test.y.shape
    assert np.allclose(forecasts.drift, data.test.last_observed + params.drift)
    assert np.allclose(forecasts.mean, params.mean)
    expected_ar1 = params.ar1_intercept + params.ar1_slope * data.test.last_observed
    assert np.allclose(forecasts.ar1, expected_ar1)
    last = np.column_stack([data.test.X[:, -1, :], data.test.last_observed])
    expected_linear = params.linear_intercept + (
        (last - params.linear_mean) / params.linear_std
    ) @ (params.linear_weights)
    assert np.allclose(forecasts.linear, expected_linear)


def test_baselines_fit_on_train_only_and_predict_independently() -> None:
    data = synthetic_dataset(length=300, window=8)
    params = fit_baselines(data.train)
    refit = fit_baselines(data.train)
    assert refit.drift == params.drift
    assert refit.mean == params.mean
    assert refit.ar1_intercept == params.ar1_intercept
    assert refit.ar1_slope == params.ar1_slope
    assert np.allclose(refit.linear_weights, params.linear_weights)
    altered_test = Split(
        X=data.test.X,
        y=data.test.y + 1000.0,
        last_observed=data.test.last_observed + 1000.0,
        timestamps=data.test.timestamps,
        name=data.test.name,
    )
    forecasts = predict_baselines(params, altered_test)
    assert not np.allclose(forecasts.ar1, predict_baselines(params, data.test).ar1)


def test_score_baselines_reports_mae_skill_against_persistence() -> None:
    data = synthetic_dataset(length=300, window=8)
    skills = score_baselines(data.train, data.test)
    forecasts = predict_baselines(fit_baselines(data.train), data.test)
    assert skills.drift_skill == pytest.approx(
        skill_vs_naive(data.test.y, forecasts.drift, data.test.last_observed)
    )
    assert skills.mean_skill == pytest.approx(
        skill_vs_naive(data.test.y, forecasts.mean, data.test.last_observed)
    )
    assert skills.ar1_skill == pytest.approx(
        skill_vs_naive(data.test.y, forecasts.ar1, data.test.last_observed)
    )
    assert skills.linear_skill == pytest.approx(
        skill_vs_naive(data.test.y, forecasts.linear, data.test.last_observed)
    )


def test_constant_anchor_falls_back_to_mean_baseline() -> None:
    index = np.arange(12)
    split = Split(
        X=np.zeros((12, 2, 1)),
        y=index.astype(np.float64),
        last_observed=np.full(12, 5.0),
        timestamps=pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC"),
        name="flat-anchor",
    )
    params = fit_baselines(split)
    assert params.ar1_slope == 0.0
    assert params.ar1_intercept == pytest.approx(float(np.mean(split.y)))
