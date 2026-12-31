from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ticker_ml.data.scale import Normalizer
from ticker_ml.evaluate import load_checkpoint, predict, predict_split
from ticker_ml.pipelines import synthetic_dataset, train_dataset
from ticker_ml.train import TrainConfig, train


def _tiny(length: int = 200, window: int = 10):
    return synthetic_dataset(length=length, window=window, seed=5)


def test_train_config_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        TrainConfig(learning_rate=float("nan"))


def test_normalizer_fits_only_what_it_is_given() -> None:
    train_X = np.array([[[1.0], [2.0]], [[3.0], [4.0]]])
    train_y = np.array([1.5, 3.5])
    normalizer = Normalizer.fit(train_X, train_y)
    transformed = normalizer.transform_X(train_X)
    assert abs(float(transformed.mean())) < 1e-6
    restored = normalizer.inverse_y(normalizer.transform_y(train_y))
    assert np.allclose(restored, train_y)
    assert Normalizer.from_dict(normalizer.to_dict()) == normalizer


def test_dense_training_writes_a_complete_run(tmp_path: Path) -> None:
    data = _tiny()
    config = TrainConfig(model="dense", epochs=2, hidden=8, batch_size=16, seed=1)
    result = train(data, config, tmp_path / "run")
    assert result.run_dir == tmp_path / "run"
    assert result.model_path.is_file()
    assert (result.run_dir / "metrics.json").is_file()
    assert (result.run_dir / "history.json").is_file()
    assert (result.run_dir / "run.json").is_file()
    assert set(result.metrics) == {"train", "val", "test"}
    assert result.test_metrics.n == len(data.test)
    manifest = json.loads((result.run_dir / "run.json").read_text())
    assert manifest["config"]["model"] == "dense"
    assert manifest["train/val/test_samples"] == [len(data.train), len(data.val), len(data.test)]
    assert manifest["versions"]["python"] != manifest["versions"]["torch"]
    assert manifest["input"]["rows"] == len(data.frame)
    assert manifest["input"]["start"] == data.frame.index.min().isoformat()
    assert manifest["input"]["end"] == data.frame.index.max().isoformat()
    assert manifest["input"]["prices_meta"] is None
    assert manifest["input"]["signals_meta"] is None
    assert set(manifest["baselines"]) == {
        "drift_skill",
        "mean_skill",
        "ar1_skill",
        "linear_skill",
    }
    assert all(np.isfinite(value) for value in manifest["baselines"].values())
    assert manifest["baselines"] == result.baselines.to_dict()


def test_training_artifacts_are_strict_json(tmp_path: Path) -> None:
    data = _tiny()
    result = train(
        data,
        TrainConfig(model="dense", epochs=1, hidden=8, batch_size=16, seed=1),
        tmp_path / "strict",
    )

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    for name in ("metrics.json", "run.json", "history.json"):
        json.loads((result.run_dir / name).read_text(), parse_constant=reject_constant)


def test_run_manifest_records_sidecar_provenance(tmp_path: Path) -> None:
    from ticker_ml.data.frames import save_prices, sidecar_path, write_signals
    from ticker_ml.data.windows import WindowSpec
    from ticker_ml.pipelines import prepare_dataset
    from ticker_ml.synthetic import SyntheticSpec, make_series

    series = make_series(SyntheticSpec(length=200, seed=5)).rename(columns={"value": "close"})
    prices_path = save_prices(series, tmp_path / "prices.csv")
    records = [
        {
            "ticker": "SYN",
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "sentiment_score": 0.1,
            "article_count": 1,
            "novelty_flag": False,
        }
        for stamp in series.index[::2]
    ]
    signals_path = write_signals(records, tmp_path / "signals.jsonl")
    sidecar_path(prices_path).write_text(
        json.dumps(
            {
                "ticker": "SYN",
                "timeframe": "1h",
                "command": ["tickerkit", "SYN", "--history", "--json"],
                "input_rows": 200,
                "rows": 200,
                "dropped_rows": 0,
                "missing_cells": {"volume": 0.0},
                "candle_source": "consensus",
                "coverage": {"fields": {"close": 1.0}},
            }
        )
    )
    data = prepare_dataset(
        prices_path,
        signals_path,
        spec=WindowSpec(window=10, horizon=1, features=("close",)),
    )
    result = train(
        data,
        TrainConfig(model="dense", epochs=1, hidden=8, batch_size=16, seed=1),
        tmp_path / "provenance",
    )
    manifest = json.loads((result.run_dir / "run.json").read_text())
    prices_meta = manifest["input"]["prices_meta"]
    assert prices_meta["rows"] == 200
    assert prices_meta["candle_source"] == "consensus"
    assert prices_meta["missing_cells"] == {"volume": 0.0}
    assert prices_meta["source"] == str(prices_path)
    assert manifest["input"]["signals_meta"] is None


def test_run_manifest_reports_input_coverage(tmp_path: Path) -> None:
    from dataclasses import replace

    data = _tiny()
    frame = data.frame.copy()
    frame["signals_missing"] = np.where(np.arange(len(frame)) % 2 == 0, 0.0, 1.0)
    manifest_data = replace(data, frame=frame)
    result = train(
        manifest_data,
        TrainConfig(model="dense", epochs=1, hidden=8, batch_size=16, seed=1),
        tmp_path / "coverage",
    )
    manifest = json.loads((result.run_dir / "run.json").read_text())
    coverage = manifest["input"]["coverage"]
    assert coverage["signals_missing"] == pytest.approx(0.5)
    feature = coverage["features"]["signals_missing"]
    assert feature["finite"] == len(frame)
    assert feature["missing"] == 0
    assert coverage["features"]["close"]["finite"] == len(frame)


def test_training_is_deterministic_for_a_seed(tmp_path: Path) -> None:
    data = _tiny()
    config = TrainConfig(model="dense", epochs=2, hidden=8, batch_size=16, seed=3)
    first = train(data, config, tmp_path / "a")
    second = train(data, config, tmp_path / "b")
    assert first.metrics["test"] == second.metrics["test"]
    assert torch.equal(
        torch.load(first.model_path, weights_only=True)["state_dict"]["net.1.weight"],
        torch.load(second.model_path, weights_only=True)["state_dict"]["net.1.weight"],
    )


@pytest.mark.slow
def test_all_three_models_train_one_epoch(tmp_path: Path) -> None:
    data = _tiny(length=240)
    for name in ("dense", "cnn", "lstm"):
        result = train(
            data,
            TrainConfig(model=name, epochs=1, hidden=8, filters=4, kernel=3, batch_size=32),
            tmp_path / name,
        )
        assert result.test_metrics.n == len(data.test)
        assert np.isfinite(result.test_metrics.mae)


def test_evaluate_reloads_and_predicts(tmp_path: Path) -> None:
    data = _tiny()
    result = train_dataset(
        data,
        TrainConfig(model="dense", epochs=1, hidden=8, batch_size=16),
        out_dir=tmp_path / "run",
    )
    checkpoint = load_checkpoint(result.run_dir)
    assert checkpoint.model_name == "dense"
    frame = predict_split(checkpoint, data.test)
    assert list(frame.columns) == ["actual", "predicted", "naive", "residual"]
    assert len(frame) == len(data.test)
    assert np.allclose(frame["actual"].to_numpy(), data.test.y)
    from_public_api = predict(data, result.run_dir)
    assert np.allclose(from_public_api["predicted"], frame["predicted"])


def test_missing_checkpoint_is_actionable(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    with pytest.raises(TickerMLError, match=r"no model\.pt"):
        load_checkpoint(tmp_path)


def test_bad_split_name(tmp_path: Path) -> None:
    data = _tiny()
    with pytest.raises(ValueError):
        predict(data, tmp_path, split="holdout")


def test_loss_choice_round_trips_and_trains(tmp_path: Path) -> None:
    config = TrainConfig(
        model="dense",
        epochs=1,
        hidden=8,
        batch_size=16,
        seed=2,
        loss="mae",
    )
    assert TrainConfig.from_dict(config.to_dict()) == config
    assert TrainConfig.from_dict({"model": "dense"}).loss == "huber"
    result = train(_tiny(), config, tmp_path / "run")
    assert np.isfinite(result.test_metrics.mae)
    with pytest.raises(ValueError, match="loss must be one of"):
        TrainConfig(loss="smape")


def test_regularisation_knobs_train_and_round_trip(tmp_path: Path) -> None:
    data = _tiny()
    config = TrainConfig(
        model="dense",
        epochs=2,
        hidden=8,
        batch_size=16,
        seed=2,
        weight_decay=1e-2,
        dropout=0.1,
        grad_clip=1.0,
    )
    assert TrainConfig.from_dict(config.to_dict()) == config
    result = train(data, config, tmp_path / "run")
    assert np.isfinite(result.test_metrics.mae)
    assert TrainConfig.from_dict({"model": "dense"}).weight_decay == 0.0
    for kwargs in ({"weight_decay": -1.0}, {"dropout": 1.0}, {"grad_clip": -0.1}):
        with pytest.raises(ValueError):
            TrainConfig(**kwargs)


def test_malformed_checkpoint_is_actionable(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    run = tmp_path / "bad"
    run.mkdir()
    torch.save({"state_dict": {}}, run / "model.pt")
    with pytest.raises(TickerMLError, match="invalid checkpoint"):
        load_checkpoint(run)
