from __future__ import annotations

import numpy as np
import pytest

from ticker_ml.data.scale import Normalizer
from ticker_ml.data.targets import predictions_to_price, target_values
from ticker_ml.data.windows import WindowSpec
from ticker_ml.metrics import evaluate
from ticker_ml.pipelines import synthetic_dataset


def test_delta_target_is_y_minus_last_observed() -> None:
    data = synthetic_dataset(length=200, window=8)
    split = data.train
    delta = target_values(split, "delta")
    assert np.allclose(delta, split.y - split.last_observed)
    assert np.array_equal(target_values(split, "level"), split.y)


def test_delta_predictions_reconstruct_price_units() -> None:
    data = synthetic_dataset(length=200, window=8)
    split = data.test
    normalizer = Normalizer.fit(data.train.X, target_values(data.train, "delta"))
    scaled = normalizer.transform_y(target_values(split, "delta"))
    restored = predictions_to_price(scaled, split.last_observed, normalizer, "delta")
    assert np.allclose(restored, split.y)
    level_scaled = normalizer.transform_y(split.y)
    assert np.allclose(
        predictions_to_price(level_scaled, split.last_observed, normalizer, "level"),
        split.y,
    )


def test_naive_delta_forecast_has_zero_skill() -> None:
    data = synthetic_dataset(length=200, window=8)
    split = data.test
    normalizer = Normalizer.fit(data.train.X, target_values(data.train, "delta"))
    zeros = np.zeros(len(split))
    naive = predictions_to_price(
        normalizer.transform_y(zeros), split.last_observed, normalizer, "delta"
    )
    metrics = evaluate(split.y, naive, split.last_observed)
    assert metrics.skill_score == pytest.approx(0.0, abs=1e-8)


def test_target_mode_validation_and_legacy_default() -> None:
    assert WindowSpec().target_mode == "delta"
    legacy = WindowSpec(window=5, features=("close",)).to_dict()
    legacy.pop("target_mode")
    assert WindowSpec.from_dict(legacy).target_mode == "level"
    with pytest.raises(ValueError, match="target_mode"):
        WindowSpec(target_mode="returns")


def test_predictions_to_price_rejects_unknown_mode() -> None:
    data = synthetic_dataset(length=100, window=4)
    normalizer = Normalizer.fit(data.train.X, data.train.y)
    with pytest.raises(ValueError, match="target_mode"):
        predictions_to_price(data.test.y, data.test.last_observed, normalizer, "nope")
