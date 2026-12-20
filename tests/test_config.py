from __future__ import annotations

from pathlib import Path

import pytest

from ticker_ml.config import Config, slugify_ticker


def test_slugify_ticker() -> None:
    assert slugify_ticker("BTC/USD") == "BTC_USD"
    assert slugify_ticker("eth-usd") == "ETH_USD"
    assert slugify_ticker(" sol usd ") == "SOL_USD"


def test_slugify_rejects_empty() -> None:
    with pytest.raises(ValueError):
        slugify_ticker("///")


def test_paths_are_data_dir_relative(tmp_path: Path) -> None:
    config = Config(data_dir=tmp_path, runs_dir=tmp_path / "runs")
    assert config.prices_path("BTC/USD", "1h") == tmp_path / "BTC_USD_1h_prices.csv"
    assert config.signals_path("eth-usd") == tmp_path / "ETH_USD_signals.jsonl"
    assert config.run_path("demo") == tmp_path / "runs" / "demo"


def test_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TICKER_ML_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("TICKER_ML_RUNS_DIR", str(tmp_path / "r"))
    monkeypatch.setenv("TICKER_ML_TICKERKIT", "/opt/tickerkit")
    monkeypatch.setenv("TICKER_ML_TIMEOUT", "42")
    config = Config.from_env()
    assert config.data_dir == tmp_path / "d"
    assert config.runs_dir == tmp_path / "r"
    assert config.tickerkit_bin == "/opt/tickerkit"
    assert config.timeout_seconds == 42.0


def test_from_env_rejects_bad_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TICKER_ML_TIMEOUT", "0")
    with pytest.raises(ValueError):
        Config.from_env()


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "abc"])
def test_from_env_rejects_non_finite_or_non_numeric_timeout(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("TICKER_ML_TIMEOUT", raw)
    with pytest.raises(ValueError):
        Config.from_env()


@pytest.mark.parametrize("bad", ["", "../1h", "1h*", "1/2", "1h 2"])
def test_prices_path_rejects_unsafe_timeframes(tmp_path: Path, bad: str) -> None:
    config = Config(data_dir=tmp_path)
    with pytest.raises(ValueError):
        config.prices_path("BTC/USD", bad)
