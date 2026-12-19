from __future__ import annotations

import json
from pathlib import Path

import pytest

from ticker_ml.cli import build_parser, main
from ticker_ml.data.frames import save_prices
from ticker_ml.synthetic import SyntheticSpec, make_series


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_rejects_unknown_model() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["demo", "--models", "dense,transformer"])


def test_demo_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "demo",
            "--length",
            "220",
            "--window",
            "8",
            "--epochs",
            "1",
            "--models",
            "dense",
            "--out",
            str(tmp_path / "demo"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "dense" in out
    assert "skill" in out


def test_show_reads_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(
        json.dumps(
            {
                "test": {
                    "n": 3,
                    "mae": 0.5,
                    "rmse": 0.6,
                    "mape": 1.0,
                    "smape": 1.0,
                    "naive_mae": 1.0,
                    "naive_mape": 2.0,
                    "skill_score": 0.5,
                    "direction_accuracy": 0.5,
                }
            }
        )
    )
    assert main(["show", "--run", str(run)]) == 0
    assert "skill=0.500" in capsys.readouterr().out


def test_predict_reloads_run_and_writes_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series = make_series(SyntheticSpec(length=220, seed=3)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
    run = tmp_path / "run"
    assert (
        main(
            [
                "train",
                "--prices",
                str(prices),
                "--features",
                "close",
                "--model",
                "dense",
                "--window",
                "8",
                "--epochs",
                "1",
                "--hidden",
                "8",
                "--batch-size",
                "16",
                "--out",
                str(run),
            ]
        )
        == 0
    )
    capsys.readouterr()

    out = tmp_path / "predictions.csv"
    assert (
        main(
            [
                "predict",
                "--run",
                str(run),
                "--prices",
                str(prices),
                "--split",
                "test",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "split: test" in printed
    assert "naive MAE=" in printed
    assert "skill=" in printed
    rows = out.read_text().strip().splitlines()
    assert rows[0] == "timestamp,actual,predicted,naive,residual"
    assert len(rows) == 1 + (int(220 * 0.15) - 8)


def test_show_missing_run_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["show", "--run", str(tmp_path / "nope")]) == 1
    assert "error:" in capsys.readouterr().err


def test_show_malformed_metrics_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"test": {"n": 3}}))
    assert main(["show", "--run", str(run)]) == 1
    assert "invalid metrics" in capsys.readouterr().err


def test_show_unreadable_metrics_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_bytes(b"\xff\xfe")
    assert main(["show", "--run", str(run)]) == 1
    assert "could not read metrics" in capsys.readouterr().err


def test_show_non_finite_sample_count_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    metrics = {
        "n": float("inf"),
        "mae": 0.5,
        "rmse": 0.6,
        "mape": 1.0,
        "smape": 1.0,
        "naive_mae": 1.0,
        "naive_mape": 2.0,
        "skill_score": 0.5,
        "direction_accuracy": 0.5,
    }
    (run / "metrics.json").write_text(json.dumps({"test": metrics}))
    assert main(["show", "--run", str(run)]) == 1
    assert "invalid metrics" in capsys.readouterr().err


def test_doctor_prints_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TICKER_ML_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TICKER_ML_RUNS_DIR", str(tmp_path / "runs"))
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "ticker-ml" in out
    assert "torch" in out
    assert str(tmp_path / "data") in out


def test_train_requires_prices() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train"])


def test_fetch_reports_missing_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("ticker_ml.sources.shutil.which", lambda name: None)
    monkeypatch.delenv("TICKER_ML_TICKERKIT", raising=False)
    assert main(["fetch", "BTC/USD"]) == 1
    assert "tickerkit was not found" in capsys.readouterr().err
