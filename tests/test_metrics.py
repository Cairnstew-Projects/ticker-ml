from __future__ import annotations

import math

import numpy as np
import pytest

from ticker_ml.metrics import evaluate, mae, mape, rmse, smape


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
    assert improved.skill_score > 0
    # A forecast that always predicts "no move" gets no direction right.
    assert equal.direction_accuracy == 0.0
    assert improved.direction_accuracy > 0.0


def test_direction_accuracy_is_nan_when_price_never_moves() -> None:
    metrics = evaluate([5.0, 5.0], [5.0, 5.0], [5.0, 5.0])
    assert math.isnan(metrics.direction_accuracy)
    assert metrics.skill_score != metrics.skill_score


def test_metrics_round_trip() -> None:
    metrics = evaluate([1.0, 2.0], [1.1, 1.9], [0.9, 2.1])
    assert type(metrics).from_dict(metrics.to_dict()) == metrics
