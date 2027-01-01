from __future__ import annotations

import json
from pathlib import Path

import pytest

from ticker_ml.cli import build_parser, main
from ticker_ml.data.frames import save_prices, write_signals
from ticker_ml.evaluate import load_checkpoint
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


def test_inspect_summarises_canonical_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series = make_series(SyntheticSpec(length=100, seed=5)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
    records = [
        {
            "ticker": "SYN",
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "sentiment_score": 0.2,
            "article_count": 1,
            "novelty_flag": False,
        }
        for stamp in series.index[::2]
    ]
    signals = write_signals(records, tmp_path / "signals.jsonl")

    assert main(["inspect", "--prices", str(prices), "--signals", str(signals), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bars"] == 100
    assert payload["aligned_rows"] == 100
    assert payload["spacing"] == "1h"
    assert payload["gap_count"] == 0
    assert payload["missing_bars"] == 0
    assert payload["max_gap_bars"] == 0
    assert payload["news_coverage"] == pytest.approx(0.5)
    assert payload["missing"]["close"] == 0.0
    assert payload["missing"]["volume"] == 1.0

    assert main(["inspect", "--prices", str(prices)]) == 0
    text = capsys.readouterr().out
    assert "news coverage: 0.0% of bars" in text
    assert "sentiment columns are neutral" in text


def test_inspect_reports_price_gaps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    series = make_series(SyntheticSpec(length=12, seed=5)).rename(columns={"value": "close"})
    gapped = series.drop(series.index[[3, 4, 8]])
    prices = save_prices(gapped, tmp_path / "prices.csv")

    assert main(["inspect", "--prices", str(prices), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bars"] == 9
    assert payload["gap_count"] == 2
    assert payload["missing_bars"] == 3
    assert payload["max_gap_bars"] == 2

    assert main(["inspect", "--prices", str(prices), "--frequency", "h", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gap_count"] == 2

    assert main(["inspect", "--prices", str(prices)]) == 0
    text = capsys.readouterr().out
    assert "gaps: 2 (missing 3 bars, largest 2 bars)" in text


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

    assert main(["show", "--run", str(run), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["test"]["skill_score"] == 0.5
    assert payload["test"]["n"] == 3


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
    assert "skill RMSE=" in printed
    rows = out.read_text().strip().splitlines()
    assert rows[0] == "timestamp,actual,predicted,naive,residual"
    assert len(rows) == 1 + (int(220 * 0.15) - 8)

    json_out = tmp_path / "predictions-json.csv"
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
                str(json_out),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["run"] == str(run)
    assert payload["split"] == "test"
    assert payload["samples"] == len(rows) - 1
    assert payload["metrics"]["n"] == payload["samples"]
    assert payload["metrics"]["naive_mae"] > 0
    assert payload["out"] == str(json_out)
    assert json_out.is_file()


def test_show_missing_run_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["show", "--run", str(tmp_path / "nope")]) == 1
    assert "error:" in capsys.readouterr().err


def test_show_prints_reference_baselines_from_run_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
    (run / "run.json").write_text(
        json.dumps(
            {
                "baselines": {
                    "drift_skill": 0.1,
                    "mean_skill": -2.0,
                    "ar1_skill": 0.2,
                    "linear_skill": 0.3,
                }
            }
        )
    )
    assert main(["show", "--run", str(run)]) == 0
    out = capsys.readouterr().out
    assert "test reference baselines (fit on train):" in out
    for label in ("drift=0.100", "mean=-2.000", "ar1=0.200", "linear=0.300"):
        assert label in out

    assert main(["show", "--run", str(run), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["baselines"]["linear_skill"] == 0.3


def test_show_rejects_malformed_baselines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
    (run / "run.json").write_text(json.dumps({"baselines": {"drift_skill": 0.1}}))
    assert main(["show", "--run", str(run)]) == 1
    assert "invalid baselines" in capsys.readouterr().err


def test_train_can_target_a_non_close_feature(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series = make_series(SyntheticSpec(length=260, seed=4)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
    run = tmp_path / "run"
    assert (
        main(
            [
                "train",
                "--prices",
                str(prices),
                "--features",
                "close,close_return",
                "--target",
                "close_return",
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
    checkpoint = load_checkpoint(run)
    assert checkpoint.spec.target == "close_return"
    assert checkpoint.spec.features == ("close", "close_return")


def test_train_exposes_split_fractions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    series = make_series(SyntheticSpec(length=260, seed=6)).rename(columns={"value": "close"})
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
                "--train-fraction",
                "0.6",
                "--val-fraction",
                "0.2",
                "--test-fraction",
                "0.2",
                "--out",
                str(run),
            ]
        )
        == 0
    )
    capsys.readouterr()
    checkpoint = load_checkpoint(run)
    assert checkpoint.spec.train_fraction == 0.6
    assert checkpoint.spec.val_fraction == 0.2
    assert checkpoint.spec.test_fraction == 0.2


def test_train_prints_reference_baselines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series = make_series(SyntheticSpec(length=260, seed=6)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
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
                str(tmp_path / "run"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "test reference baselines (fit on train):" in out
    for label in ("drift=", "mean=", "ar1=", "linear="):
        assert label in out


def test_train_rejects_bad_split_fractions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series = make_series(SyntheticSpec(length=260, seed=6)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
    assert (
        main(
            [
                "train",
                "--prices",
                str(prices),
                "--features",
                "close",
                "--train-fraction",
                "0.8",
                "--val-fraction",
                "0.15",
                "--test-fraction",
                "0.15",
                "--out",
                str(tmp_path / "run"),
            ]
        )
        == 1
    )
    assert "split fractions must sum to 1.0" in capsys.readouterr().err


def test_train_allows_target_outside_features(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    series = make_series(SyntheticSpec(length=220, seed=4)).rename(columns={"value": "close"})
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
                "--target",
                "close_return",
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
    checkpoint = load_checkpoint(run)
    assert checkpoint.spec.target == "close_return"
    assert checkpoint.spec.features == ("close",)


def test_train_rejects_unknown_target(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    series = make_series(SyntheticSpec(length=120, seed=4)).rename(columns={"value": "close"})
    prices = save_prices(series, tmp_path / "prices.csv")
    assert (
        main(
            [
                "train",
                "--prices",
                str(prices),
                "--features",
                "close",
                "--target",
                "nope",
                "--out",
                str(tmp_path / "run"),
            ]
        )
        == 1
    )
    assert "missing required column" in capsys.readouterr().err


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


def test_train_and_walk_forward_parse_loss_choice() -> None:
    parser = build_parser()
    assert parser.parse_args(["train", "--prices", "prices.csv"]).loss == "huber"
    assert parser.parse_args(["train", "--prices", "prices.csv", "--loss", "mae"]).loss == "mae"
    walk = parser.parse_args(["walk-forward", "--prices", "prices.csv", "--loss", "mse"])
    assert walk.loss == "mse"


def test_fetch_reports_missing_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("ticker_ml.sources.shutil.which", lambda name: None)
    monkeypatch.delenv("TICKER_ML_TICKERKIT", raising=False)
    assert main(["fetch", "BTC/USD"]) == 1
    assert "tickerkit was not found" in capsys.readouterr().err


def test_show_rejects_malformed_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text('{"test": {"n": 1}}\n')
    assert main(["show", "--run", str(run)]) == 1
    assert "invalid test metrics" in capsys.readouterr().err


def test_show_rejects_overflowing_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(
        '{"test": {"n": 1e999, "mae": 1, "rmse": 1, "mape": 1, "smape": 1, '
        '"naive_mae": 1, "naive_mape": 1, "skill_score": 1, "direction_accuracy": 1}}\n'
    )
    assert main(["show", "--run", str(run)]) == 1
    assert "invalid test metrics" in capsys.readouterr().err
