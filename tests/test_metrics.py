from __future__ import annotations

import math

import numpy as np
import pytest

from ticker_ml.metrics import (
    Metrics,
    evaluate,
    mae,
    mape,
    move_regime_skill,
    rmse,
    skill_vs_naive,
    smape,
)
from ticker_ml.render import comparison_table, metrics_block


def test_basic_errors() -> None:
    assert mae([1, 2], [1, 4]) == 1.0
    assert rmse([1, 2], [1, 4]) == math.sqrt(2)
    assert mape([1, 2], [1, 4]) == pytest.approx(50.0)
    assert smape([1, 2], [1, 4]) == pytest.approx(np.mean([0.0, 2 * 2 / 6]) * 100)


def test_mape_skips_near_zero_truth_instead_of_exploding() -> None:
    assert math.isnan(mape([0, 0], [1, 2]))
    # one usable point out of two
    assert mape([0, 10], [1, 11]) == pytest.approx(10.0)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        mae([1, 2], [1])


def test_naive_baseline_skill() -> None:
    truth = np.array([10.0, 20.0, 30.0])
    naive = np.array([9.0, 19.0, 29.0])
    better = np.array([9.5, 19.5, 29.5])
    equal = evaluate(truth, naive, naive)
    improved = evaluate(truth, better, naive)
    assert equal.skill_score == pytest.approx(0.0)
    assert equal.skill_rmse == pytest.approx(0.0)
    assert equal.naive_rmse == pytest.approx(1.0)
    assert improved.skill_score == pytest.approx(0.5)
    assert improved.skill_rmse == pytest.approx(0.5)
    # A forecast that always predicts "no move" gets no direction right.
    assert equal.direction_accuracy == 0.0
    assert improved.direction_accuracy > 0.0


def test_rmse_skill_is_reported_separately_from_mae_skill() -> None:
    truth = np.array([0.0, 0.0, 10.0])
    naive = np.array([0.0, 0.0, 0.0])
    pred = np.array([0.5, 0.5, 10.0])
    metrics = evaluate(truth, pred, naive)
    expected_naive_rmse = math.sqrt(np.mean([0.0, 0.0, 100.0]))
    expected_rmse = math.sqrt(np.mean([0.25, 0.25, 0.0]))
    assert metrics.naive_rmse == pytest.approx(expected_naive_rmse)
    assert metrics.skill_rmse == pytest.approx(1.0 - expected_rmse / expected_naive_rmse)
    assert metrics.skill_rmse > metrics.skill_score


def test_direction_accuracy_is_nan_when_price_never_moves() -> None:
    metrics = evaluate([5.0, 5.0], [5.0, 5.0], [5.0, 5.0])
    assert math.isnan(metrics.direction_accuracy)
    assert metrics.skill_score != metrics.skill_score
    assert metrics.skill_rmse != metrics.skill_rmse


def test_metrics_round_trip() -> None:
    metrics = evaluate([1.0, 2.0], [1.1, 1.9], [0.9, 2.1])
    assert type(metrics).from_dict(metrics.to_dict()) == metrics


def test_from_dict_defaults_rmse_skill_to_nan_for_older_runs() -> None:
    legacy = evaluate([1.0, 2.0], [1.1, 1.9], [0.9, 2.1]).to_dict()
    del legacy["naive_rmse"]
    del legacy["skill_rmse"]
    del legacy["naive_smape"]
    del legacy["skill_smape"]
    loaded = Metrics.from_dict(legacy)
    assert math.isnan(loaded.naive_rmse)
    assert math.isnan(loaded.skill_rmse)
    assert math.isnan(loaded.naive_smape)
    assert math.isnan(loaded.skill_smape)


def test_naive_smape_and_skill_are_reported() -> None:
    truth = np.array([10.0, 20.0, 30.0])
    naive = np.array([9.0, 19.0, 29.0])
    pred = np.array([9.5, 19.5, 29.5])
    metrics = evaluate(truth, pred, naive)
    expected_naive = smape(truth, naive)
    expected_model = smape(truth, pred)
    assert metrics.naive_smape == pytest.approx(expected_naive)
    assert metrics.skill_smape == pytest.approx(1.0 - expected_model / expected_naive)


def test_skill_vs_naive_matches_evaluate() -> None:
    truth = np.array([10.0, 20.0, 30.0])
    naive = np.array([9.0, 19.0, 29.0])
    pred = np.array([9.5, 19.5, 29.5])
    assert skill_vs_naive(truth, pred, naive) == pytest.approx(
        evaluate(truth, pred, naive).skill_score
    )
    assert math.isnan(skill_vs_naive([1.0], [1.0], [1.0]))


def test_move_regime_skill_splits_small_and_large_moves() -> None:
    truth = np.array([2.0, 4.0, 10.0, 20.0])
    naive = np.array([1.0, 3.0, 0.0, 0.0])
    pred = np.array([2.0, 4.0, 9.0, 18.0])
    regimes = move_regime_skill(truth, pred, naive)
    assert regimes.small_n == 2
    assert regimes.large_n == 2
    assert regimes.small_skill == pytest.approx(1.0)
    assert regimes.large_skill == pytest.approx(0.9)
    with pytest.raises(ValueError, match="quantile"):
        move_regime_skill(truth, pred, naive, quantile=1.5)


def test_move_regime_skill_is_nan_for_empty_groups() -> None:
    regimes = move_regime_skill([5.0, 5.0], [5.0, 5.0], [5.0, 5.0])
    assert math.isnan(regimes.small_skill)
    assert math.isnan(regimes.large_skill)


def test_render_includes_naive_baseline_in_both_tables() -> None:
    metrics = evaluate([1.0, 2.0], [1.1, 1.9], [0.9, 2.1])
    table = comparison_table([("dense", metrics)])
    assert "naive" in table
    assert "skillRMSE" in table
    block = metrics_block(metrics)
    assert "naive sMAPE=" in block
    assert "skill sMAPE=" in block
