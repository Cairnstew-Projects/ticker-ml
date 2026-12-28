from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ticker_ml.data.frames import align
from ticker_ml.data.scale import Normalizer
from ticker_ml.data.targets import predictions_to_price, target_values
from ticker_ml.data.windows import WindowSpec, build_windows
from ticker_ml.metrics import evaluate
from ticker_ml.pipelines import synthetic_dataset


def _positive_dataset():
    index = pd.date_range("2026-01-01", periods=200, freq="h", tz="UTC", name="timestamp")
    closes = 100.0 * np.exp(0.02 * np.sin(np.arange(200) / 5.0))
    frame = align(pd.DataFrame({"close": closes}, index=index), None)
    return build_windows(frame, WindowSpec(window=8, features=("close",)))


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


def test_log_target_round_trips_and_zero_delta_is_naive() -> None:
    data = _positive_dataset()
    split = data.test
    normalizer = Normalizer.fit(data.train.X, target_values(data.train, "log"))
    log_targets = target_values(split, "log")
    assert np.allclose(log_targets, np.log(split.y / split.last_observed))
    scaled = normalizer.transform_y(log_targets)
    restored = predictions_to_price(scaled, split.last_observed, normalizer, "log")
    assert np.allclose(restored, split.y)
    zeros = np.zeros(len(split))
    naive = predictions_to_price(
        normalizer.transform_y(zeros), split.last_observed, normalizer, "log"
    )
    assert np.allclose(naive, split.last_observed)
    metrics = evaluate(split.y, naive, split.last_observed)
    assert metrics.skill_score == pytest.approx(0.0, abs=1e-8)


def test_log_target_rejects_non_positive_values() -> None:
    data = _positive_dataset()
    split = data.test
    broken = type(split)(
        X=split.X,
        y=split.y,
        last_observed=np.zeros(len(split)),
        timestamps=split.timestamps,
        name=split.name,
    )
    with pytest.raises(ValueError, match="strictly positive"):
        target_values(broken, "log")
    normalizer = Normalizer.fit(data.train.X, target_values(data.train, "delta"))
    with pytest.raises(ValueError, match="strictly positive"):
        predictions_to_price(np.zeros(len(split)), np.zeros(len(split)), normalizer, "log")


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
