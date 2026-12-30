from __future__ import annotations

import numpy as np
import pytest

from ticker_ml.data.windows import DEFAULT_FEATURES, WindowSpec, build_windows
from ticker_ml.errors import DataContractError
from ticker_ml.pipelines import synthetic_dataset


def test_synthetic_dataset_shapes() -> None:
    data = synthetic_dataset(length=300, window=20, horizon=1)
    assert len(data.train) == int(300 * 0.7) - 20
    assert len(data.val) == int(300 * 0.15) - 20
    assert len(data.test) == (300 - int(300 * 0.7) - int(300 * 0.15)) - 20
    for split in (data.train, data.val, data.test):
        assert split.X.shape[1:] == (20, 1)
        assert split.y.shape == (len(split),)
        assert len(split.timestamps) == len(split)
        assert np.isfinite(split.X).all()


def test_split_windows_do_not_straddle_boundaries() -> None:
    data = synthetic_dataset(length=500, window=10)
    train_end = data.train.timestamps.max()
    val_start = data.val.timestamps.min()
    test_start = data.test.timestamps.min()
    assert train_end < val_start <= data.val.timestamps.max() < test_start


def test_offset_horizon_moves_target() -> None:
    one = synthetic_dataset(length=300, window=10, horizon=1)
    three = synthetic_dataset(length=300, window=10, horizon=3)
    assert len(three.train) == len(one.train) - 2
    assert three.train.timestamps[0] > one.train.timestamps[0]


def test_target_and_feature_validation(price_frame) -> None:
    with pytest.raises(DataContractError):
        build_windows(price_frame, WindowSpec(window=10, features=("close", "nope")))
    with pytest.raises(DataContractError):
        build_windows(price_frame, WindowSpec(window=10, target="nope"))


def test_duplicate_index_rejected(price_frame) -> None:
    broken = price_frame.copy()
    broken = broken.iloc[[0, 0, 1, 2]].copy()
    with pytest.raises(DataContractError):
        build_windows(broken, WindowSpec(window=5, features=("close",)))


def test_too_short_split_is_actionable() -> None:
    with pytest.raises(DataContractError, match="fetch a longer history"):
        synthetic_dataset(length=60, window=40)


def test_spec_round_trip() -> None:
    spec = WindowSpec(window=7, horizon=2, features=("close", "signals_missing"))
    assert WindowSpec.from_dict(spec.to_dict()) == spec


def test_spec_rejects_bad_fractions() -> None:
    with pytest.raises(ValueError):
        WindowSpec(window=5, train_fraction=0.8)
    with pytest.raises(ValueError):
        WindowSpec(window=5, train_fraction=float("nan"))
    with pytest.raises(ValueError):
        WindowSpec(window=0)
    with pytest.raises(ValueError):
        WindowSpec(features=("close", "close"))


def test_target_can_be_outside_features(price_frame) -> None:
    spec = WindowSpec(window=10, features=("close",), target="close_return")
    data = build_windows(price_frame, spec)
    assert data.train.X.shape[-1] == 1
    expected = price_frame["close_return"].to_numpy()
    target_row = 10
    assert data.train.y[0] == pytest.approx(expected[target_row])
    # The input window still carries only the requested feature.
    assert data.train.X[0, :, 0] == pytest.approx(
        price_frame["close"].to_numpy()[:10],
    )


def test_non_finite_target_is_rejected(price_frame) -> None:
    frame = price_frame.copy()
    frame.loc[frame.index[30], "close_return"] = np.nan
    spec = WindowSpec(window=10, features=("close",), target="close_return")
    with pytest.raises(DataContractError, match=r"close_return.*non-finite"):
        build_windows(frame, spec)


def test_aligned_volatility_feature_is_trainable(price_frame) -> None:
    data = build_windows(price_frame, WindowSpec(window=10, features=("close", "close_volatility")))
    assert data.train.X.shape[-1] == 2


def test_default_features_include_the_sentiment_contract() -> None:
    assert "sentiment_score" in DEFAULT_FEATURES
    assert "signals_missing" in DEFAULT_FEATURES


def test_non_finite_feature_is_rejected_with_actionable_error(price_frame) -> None:
    frame = price_frame.copy()
    frame["volume"] = np.nan
    with pytest.raises(DataContractError, match=r"volume.*non-finite"):
        build_windows(frame, WindowSpec(window=10, features=("close", "volume")))
