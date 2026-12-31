from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ticker_ml.data.windows import WindowSpec
from ticker_ml.errors import DataContractError
from ticker_ml.train import TrainConfig
from ticker_ml.walkforward import (
    WalkForwardSpec,
    fold_bounds,
    walk_forward,
    walkforward_table,
)


def _bounds(rows: int = 400):
    spec = WindowSpec(window=5, horizon=1, features=("close",))
    wf_spec = WalkForwardSpec(folds=2, val_bars=20, min_train_bars=80)
    return spec, wf_spec, fold_bounds(rows, spec, wf_spec)


def test_fold_bounds_respect_purge_and_order() -> None:
    spec, wf_spec, bounds = _bounds()
    purge = wf_spec.purge_for(spec)
    assert len(bounds) == 2
    for left, right in pairwise(bounds):
        assert left.test_end == right.test_start
        assert left.train_end + purge <= left.val_start
        assert left.val_end + purge <= left.test_start
        assert left.train_start < left.train_end
    assert bounds[-1].test_end == 400
    assert bounds[0].test_start >= 80 + purge + 20 + purge


def test_fold_bounds_reject_short_series() -> None:
    spec = WindowSpec(window=5, horizon=1, features=("close",))
    wf_spec = WalkForwardSpec(folds=3, val_bars=20, min_train_bars=200)
    with pytest.raises(DataContractError, match="not enough bars"):
        fold_bounds(230, spec, wf_spec)


def test_fold_bounds_reject_short_val_window() -> None:
    spec = WindowSpec(window=10, horizon=2, features=("close",))
    wf_spec = WalkForwardSpec(folds=1, val_bars=5, min_train_bars=20)
    with pytest.raises(ValueError, match="val_bars"):
        fold_bounds(100, spec, wf_spec)


def test_walk_forward_scores_each_fold_and_summarises(
    price_frame: pd.DataFrame, tmp_path: Path
) -> None:
    spec = WindowSpec(window=5, horizon=1, features=("close",))
    wf_spec = WalkForwardSpec(folds=2, val_bars=20, min_train_bars=80)
    config = TrainConfig(model="dense", epochs=1, hidden=8, batch_size=16, seed=1)
    result = walk_forward(
        price_frame,
        spec,
        config,
        wf_spec=wf_spec,
        seeds=(1, 2),
        out_dir=tmp_path / "wf",
    )
    assert len(result.results) == 4
    assert result.summary.runs == 4
    assert result.summary.folds == 2
    assert result.summary.seeds == 2
    bounds = fold_bounds(len(price_frame), spec, wf_spec)
    seen_manifests: set[tuple[int, str, str]] = set()
    for row in result.results:
        assert row.test_end > row.test_start
        assert row.test_start > row.train_end
        assert row.metrics.n > 0
        assert (row.run_dir / "metrics.json").is_file()
        manifest = json.loads((row.run_dir / "run.json").read_text())
        bound = bounds[row.fold]
        assert manifest["input"]["rows"] == bound.test_end - bound.train_start
        assert manifest["input"]["start"] == price_frame.index[bound.train_start].isoformat()
        assert manifest["input"]["end"] == price_frame.index[bound.test_end - 1].isoformat()
        seen_manifests.add(
            (manifest["input"]["rows"], manifest["input"]["start"], manifest["input"]["end"])
        )
    assert len(seen_manifests) == wf_spec.folds
    skill_rmse = [row.metrics.skill_rmse for row in result.results]
    finite_skill_rmse = np.array([value for value in skill_rmse if np.isfinite(value)])
    assert result.summary.median_skill_rmse == pytest.approx(float(np.median(finite_skill_rmse)))
    assert result.summary.mean_skill_rmse == pytest.approx(float(np.mean(finite_skill_rmse)))
    assert result.summary.min_skill_rmse == pytest.approx(float(np.min(finite_skill_rmse)))
    assert result.summary.max_skill_rmse == pytest.approx(float(np.max(finite_skill_rmse)))
    assert result.summary.beat_rate_rmse == pytest.approx(float(np.mean(finite_skill_rmse > 0.0)))
    naive_rmse = [row.metrics.naive_rmse for row in result.results]
    assert result.summary.median_naive_rmse == pytest.approx(
        float(np.median([value for value in naive_rmse if np.isfinite(value)]))
    )
    for row in result.results:
        assert row.regimes.small_n + row.regimes.large_n == row.metrics.n
    table = walkforward_table(result)
    assert "median skill=" in table
    assert "median skillRMSE=" in table
    assert "naiveRMSE" in table
    assert "skillRMSE" in table
    assert "bootstrap CI=" in table
    assert "median skill by move size:" in table
    assert "baseline median skill:" in table
    assert "model beats AR1=" in table
    assert "beats linear=" in table
    payload = result.to_dict()
    assert payload["walk_forward"]["purge_bars"] == 6
    for key in (
        "median_skill_rmse",
        "mean_skill_rmse",
        "min_skill_rmse",
        "max_skill_rmse",
        "beat_rate_rmse",
        "median_naive_rmse",
        "median_skill_smape",
        "mean_skill_smape",
        "min_skill_smape",
        "max_skill_smape",
        "beat_rate_smape",
        "median_naive_smape",
        "ci95_skill_low",
        "ci95_skill_high",
        "ci95_skill_rmse_low",
        "ci95_skill_rmse_high",
        "median_small_move_skill",
        "median_large_move_skill",
        "median_baseline_drift_skill",
        "median_baseline_mean_skill",
        "median_baseline_ar1_skill",
        "median_baseline_linear_skill",
        "model_beats_ar1",
        "model_beats_linear",
    ):
        assert key in payload["summary"]
    assert payload["summary"]["ci95_skill_low"] <= payload["summary"]["ci95_skill_high"]
    assert payload["summary"]["median_skill_rmse"] == result.summary.median_skill_rmse
    assert "regimes" in payload["results"][0]
    assert "baselines" in payload["results"][0]
    assert set(payload["results"][0]["baselines"]) == {
        "drift_skill",
        "mean_skill",
        "ar1_skill",
        "linear_skill",
    }
    assert len(payload["results"]) == 4

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    saved = json.loads(
        (result.out_dir / "walkforward.json").read_text(), parse_constant=reject_constant
    )
    assert saved["summary"] == payload["summary"]


def test_walk_forward_requires_a_seed(price_frame: pd.DataFrame, tmp_path: Path) -> None:
    spec = WindowSpec(window=5, horizon=1, features=("close",))
    with pytest.raises(ValueError, match="seed"):
        walk_forward(
            price_frame,
            spec,
            TrainConfig(model="dense", epochs=1, hidden=8),
            wf_spec=WalkForwardSpec(folds=1, val_bars=20, min_train_bars=80),
            seeds=(),
            out_dir=tmp_path / "wf",
        )


def test_walk_forward_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from ticker_ml.cli import main
    from ticker_ml.data.frames import save_prices
    from ticker_ml.synthetic import SyntheticSpec, make_series

    series = make_series(SyntheticSpec(length=400, seed=3)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
    code = main(
        [
            "walk-forward",
            "--prices",
            str(prices),
            "--features",
            "close",
            "--model",
            "dense",
            "--window",
            "5",
            "--epochs",
            "1",
            "--hidden",
            "8",
            "--batch-size",
            "16",
            "--folds",
            "2",
            "--val-bars",
            "20",
            "--min-train-bars",
            "80",
            "--out",
            str(tmp_path / "wf"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "walk-forward: dense" in out
    assert "folds beating naive" in out
