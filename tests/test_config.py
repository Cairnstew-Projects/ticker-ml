from __future__ import annotations

from pathlib import Path

import pytest

from ticker_ml.config import Config, slugify_ticker
from ticker_ml.errors import DataContractError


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


def test_run_path_rejects_traversal_and_control_characters(tmp_path: Path) -> None:
    config = Config(runs_dir=tmp_path / "runs")
    for name in ("", ".", "..", "../escape", "a/b", "a\\b", "bad\nname"):
        with pytest.raises(DataContractError):
            config.run_path(name)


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


def test_paths_reject_unsafe_timeframe() -> None:
    config = Config(data_dir=Path("data"))
    with pytest.raises(DataContractError):
        config.prices_path("BTC/USD", "../1h")
    with pytest.raises(DataContractError):
        config.prices_path("BTC/USD", "..")
    with pytest.raises(DataContractError):
        config.prices_path("BTC/USD", "*")
    with pytest.raises(DataContractError):
        config.prices_path("BTC/USD", "1 h")


def test_from_env_rejects_non_finite_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TICKER_ML_TIMEOUT", "nan")
    with pytest.raises(ValueError):
        Config.from_env()


def test_from_env_rejects_unparseable_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TICKER_ML_TIMEOUT", "soon")
    with pytest.raises(ValueError, match="TICKER_ML_TIMEOUT"):
        Config.from_env()
