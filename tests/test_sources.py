from __future__ import annotations

import json
from pathlib import Path

import pytest

from ticker_ml.config import Config
from ticker_ml.data.frames import load_prices
from ticker_ml.errors import DataContractError, SourceUnavailableError, TickerMLError
from ticker_ml.sources import (
    candles_to_frame,
    fetch_prices,
    fetch_signals,
    resolve_news_signals,
    resolve_tickerkit,
)


def _history_payload() -> dict:
    return {
        "consensus": {
            "candles": [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "open": 1.0,
                    "high": 2.0,
                    "low": 0.5,
                    "close": 1.5,
                    "volume": 10.0,
                },
                {
                    "timestamp": "2026-01-01T01:00:00Z",
                    "open": 1.5,
                    "high": 2.5,
                    "low": 1.0,
                    "close": 2.0,
                    "volume": 11.0,
                },
            ]
        }
    }


def test_candles_to_frame_falls_back_and_validates() -> None:
    payload = {"series": [{"kind": "ohlcv", "candles": _history_payload()["consensus"]["candles"]}]}
    frame = candles_to_frame(payload["series"][0]["candles"])
    assert frame["close"].tolist() == [1.5, 2.0]
    with pytest.raises(DataContractError):
        candles_to_frame([{"timestamp": "2026-01-01T00:00:00Z"}])


def test_fetch_prices_runs_tickerkit_and_writes_csv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], timeout: float) -> str:
        commands.append(command)
        assert timeout == 30.0
        return json.dumps(_history_payload())

    monkeypatch.setattr("ticker_ml.sources._run", fake_run)
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    config = Config(data_dir=tmp_path, timeout_seconds=30.0)
    result = fetch_prices("BTC/USD", timeframe="1h", start="2026-01-01", config=config)

    assert commands[0][0] == "/fake/tickerkit"
    assert "--history" in commands[0]
    assert "--json" in commands[0]
    assert result.path == tmp_path / "BTC_USD_1h_prices.csv"
    assert result.path.is_file()
    assert load_prices(result.path)["close"].tolist() == [1.5, 2.0]


def test_fetch_prices_rejects_no_candles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: '{"series": []}')
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    with pytest.raises(DataContractError, match="no candles"):
        fetch_prices("BTC", config=Config(data_dir=tmp_path))


def test_fetch_signals_parses_ndjson_and_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lines = "\n".join(
        json.dumps(record)
        for record in (
            {
                "ticker": "BTC_USD",
                "timestamp": "2026-01-01T00:00:00Z",
                "sentiment_score": 0.1,
                "article_count": 2,
                "novelty_flag": False,
            },
            {
                "ticker": "BTC_USD",
                "timestamp": "2026-01-01T01:00:00Z",
                "sentiment_score": -0.2,
                "article_count": 1,
                "novelty_flag": True,
            },
        )
    )
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: lines)
    monkeypatch.setattr(
        "ticker_ml.sources.resolve_news_signals", lambda config: "/fake/ticker-news-signals"
    )
    config = Config(data_dir=tmp_path)
    result = fetch_signals("BTC/USD", start="2026-01-01", end="2026-01-02", config=config)
    assert result.path == tmp_path / "BTC_USD_signals.jsonl"
    assert result.frame["sentiment_score"].tolist() == [0.1, -0.2]
    assert result.path.read_text().count("\n") == 2


def test_fetch_signals_rejects_empty_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: "\n")
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    with pytest.raises(TickerMLError, match="no vectors"):
        fetch_signals("BTC", start="2026-01-01", end="2026-01-02", config=Config(data_dir=tmp_path))


def test_resolve_reports_a_useful_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ticker_ml.sources.shutil.which", lambda name: None)
    with pytest.raises(SourceUnavailableError, match="tickerkit was not found"):
        resolve_tickerkit(Config(tickerkit_bin="missing-tickerkit"))
    with pytest.raises(SourceUnavailableError, match="ticker-news-signals was not found"):
        resolve_news_signals(Config(news_signals_bin="missing-tns"))


def test_run_nonzero_exit_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    class Completed:
        returncode = 2
        stderr = "boom"
        stdout = ""

    monkeypatch.setattr("ticker_ml.sources.subprocess.run", lambda *a, **k: Completed())
    from ticker_ml.sources import _run

    with pytest.raises(TickerMLError, match="exited 2: boom"):
        _run(["tickerkit", "BTC"], 5)


def test_signal_frame_requires_fields() -> None:
    from ticker_ml.sources import _signal_frame

    with pytest.raises(DataContractError):
        _signal_frame([{"timestamp": "2026-01-01T00:00:00Z"}])


@pytest.mark.parametrize(
    "line",
    [
        json.dumps(
            {
                "ticker": "BTC_USD",
                "timestamp": "2026-01-01T00:00:00Z",
                "sentiment_score": 0.1,
                "article_count": 1,
            }
        ),
        '["not", "an", "object"]',
        json.dumps(
            {
                "ticker": "BTC_USD",
                "timestamp": "not-a-timestamp",
                "sentiment_score": 0.1,
                "article_count": 1,
                "novelty_flag": False,
            }
        ),
    ],
)
def test_fetch_signals_rejects_bad_records_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str
) -> None:
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: line)
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    out = tmp_path / "signals.jsonl"
    with pytest.raises(DataContractError):
        fetch_signals(
            "BTC/USD",
            start="2026-01-01",
            end="2026-01-02",
            out=out,
            config=Config(data_dir=tmp_path),
        )
    assert not out.exists()


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_run_rejects_invalid_timeout(timeout: float) -> None:
    from ticker_ml.sources import _run

    with pytest.raises(ValueError, match="timeout"):
        _run(["tickerkit"], timeout)
