from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ticker_ml.data.frames import save_prices, write_signals
from ticker_ml.pipelines import prepare_dataset, run_demo, synthetic_dataset


def test_synthetic_dataset_is_offline_and_repeatable() -> None:
    first = synthetic_dataset(length=200, window=8, seed=4)
    second = synthetic_dataset(length=200, window=8, seed=4)
    assert first.train.X.shape == second.train.X.shape
    assert (first.train.X == second.train.X).all()


def test_prepare_dataset_joins_signals(tmp_path: Path) -> None:
    index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC", name="timestamp")
    prices = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0 + pd.RangeIndex(400),
            "volume": 1.0,
        },
        index=index,
    )
    prices_path = save_prices(prices, tmp_path / "prices.csv")
    records = [
        {
            "ticker": "BTC_USD",
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "sentiment_score": 0.5,
            "article_count": 1,
            "novelty_flag": False,
        }
        for ts in index[::2]
    ]
    signals_path = write_signals(records, tmp_path / "signals.jsonl")

    data = prepare_dataset(prices_path, signals_path, spec=None)
    assert "sentiment_score" in data.feature_names
    assert float(data.frame["signals_missing"].mean()) == pytest.approx(0.5)


def test_demo_trains_each_requested_model(tmp_path: Path) -> None:
    result = run_demo(length=220, window=8, epochs=1, models=("dense",), out_dir=tmp_path / "demo")
    assert len(result.runs) == 1
    assert result.runs[0].config.model == "dense"
    assert "dense" in result.table
    assert (tmp_path / "demo" / "comparison.txt").is_file()
