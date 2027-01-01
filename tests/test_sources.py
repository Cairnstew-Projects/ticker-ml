from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ticker_ml.config import Config
from ticker_ml.data.frames import align, load_prices, load_signals, sidecar_path
from ticker_ml.errors import DataContractError, SourceUnavailableError, TickerMLError
from ticker_ml.sources import (
    candles_to_frame,
    fetch_prices,
    fetch_signals,
    resolve_news_signals,
    resolve_tickerkit,
)


def _signals_envelope(
    records: list[dict],
    *,
    data_quality: dict | None = None,
    series: list[dict] | None = None,
    ticker: str = "BTC_USD",
) -> str:
    return json.dumps(
        {
            "schema": "ticker-news-signals/3",
            "history": [
                {
                    "ticker": ticker,
                    "granularity": "hour",
                    "vectors": records,
                    "series": [] if series is None else series,
                    "data_quality": {} if data_quality is None else data_quality,
                }
            ],
        }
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


def test_fetch_prices_preserves_optional_liquidity_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {
        "consensus": {
            "candles": [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "open": 1.0,
                    "high": 2.0,
                    "low": 0.5,
                    "close": 1.5,
                    "volume": 10.0,
                    "quote_volume": 15_000.0,
                    "trade_count": 42,
                },
                {
                    "timestamp": "2026-01-01T01:00:00Z",
                    "open": 1.5,
                    "high": 2.5,
                    "low": 1.0,
                    "close": 2.0,
                    "volume": 11.0,
                    "quote_volume": 22_000.0,
                    "trade_count": 51,
                },
            ]
        }
    }
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: json.dumps(payload))
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    result = fetch_prices(
        "BTC/USD", timeframe="1h", start="2026-01-01", config=Config(data_dir=tmp_path)
    )
    loaded = load_prices(result.path)
    assert loaded["quote_volume"].tolist() == [15_000.0, 22_000.0]
    assert loaded["trade_count"].tolist() == [42.0, 51.0]
    metadata = json.loads(sidecar_path(result.path).read_text())
    assert metadata["missing_cells"]["quote_volume"] == 0.0
    assert metadata["missing_cells"]["trade_count"] == 0.0
    assert "quote_volume" in metadata["coverage"]["fields"]


def test_fetch_prices_rejects_option_like_ticker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(command: list[str], timeout: float) -> str:
        raise AssertionError("external command must not run")

    monkeypatch.setattr("ticker_ml.sources._run", fail)
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    with pytest.raises(DataContractError, match="invalid ticker"):
        fetch_prices("--timeframe", config=Config(data_dir=tmp_path))


def test_fetch_prices_rejects_option_like_timeframe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(command: list[str], timeout: float) -> str:
        raise AssertionError("external command must not run")

    monkeypatch.setattr("ticker_ml.sources._run", fail)
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    with pytest.raises(DataContractError, match="invalid timeframe"):
        fetch_prices("BTC/USD", timeframe="--json", config=Config(data_dir=tmp_path))


def test_fetch_signals_rejects_option_like_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(command: list[str], timeout: float) -> str:
        raise AssertionError("external command must not run")

    monkeypatch.setattr("ticker_ml.sources._run", fail)
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    with pytest.raises(DataContractError, match="invalid start"):
        fetch_signals("BTC/USD", start="--from", end="2026-01-02", config=Config(data_dir=tmp_path))


def test_fetch_prices_rejects_no_candles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: '{"series": []}')
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    with pytest.raises(DataContractError, match="no candles"):
        fetch_prices("BTC", config=Config(data_dir=tmp_path))


def test_fetch_signals_parses_history_envelope_and_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []
    stdout = _signals_envelope(
        [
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
        ]
    )

    def fake_run(command: list[str], timeout: float) -> str:
        commands.append(command)
        return stdout

    monkeypatch.setattr("ticker_ml.sources._run", fake_run)
    monkeypatch.setattr(
        "ticker_ml.sources.resolve_news_signals", lambda config: "/fake/ticker-news-signals"
    )
    config = Config(data_dir=tmp_path)
    result = fetch_signals("BTC/USD", start="2026-01-01", end="2026-01-02", config=config)
    assert "--json" in commands[0]
    assert result.path == tmp_path / "BTC_USD_signals.jsonl"
    assert result.frame["sentiment_score"].tolist() == [0.1, -0.2]
    assert result.path.read_text().count("\n") == 2


def test_fetch_signals_sidecar_preserves_producer_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    record = {
        "ticker": "BTC_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.25,
        "article_count": 3,
        "novelty_flag": False,
    }
    stdout = _signals_envelope(
        [record],
        data_quality={
            "sources_used": ["wayback"],
            "errors": [],
            "articles_fetched": 3,
        },
        series=[
            {
                "source": "wayback",
                "granularity": "hour",
                "articles": [{}, {}],
                "coverage": {
                    "source": "wayback",
                    "buckets": 1,
                    "expected": 24,
                    "missing": 23,
                    "complete": False,
                },
                "provenance": {"tool": "ticker-news-signals"},
            }
        ],
    )
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: stdout)
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    result = fetch_signals(
        "BTC/USD", start="2026-01-01", end="2026-01-02", config=Config(data_dir=tmp_path)
    )
    metadata = json.loads(sidecar_path(result.path).read_text())
    producer = metadata["coverage"]["producer"]
    assert producer["data_quality"]["sources_used"] == ["wayback"]
    assert producer["data_quality"]["articles_fetched"] == 3
    source = producer["series"][0]
    assert source["source"] == "wayback"
    assert source["article_count"] == 2
    assert source["coverage"]["complete"] is False
    assert source["coverage"]["missing"] == 23
    assert source["provenance"] == {"tool": "ticker-news-signals"}


def test_fetch_signals_sidecar_marks_unavailable_producer_metadata_as_null(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    record = {
        "ticker": "BTC_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.25,
        "article_count": 3,
        "novelty_flag": False,
    }
    stdout = json.dumps({"history": [{"ticker": "BTC_USD", "vectors": [record]}]})
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: stdout)
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    result = fetch_signals(
        "BTC/USD", start="2026-01-01", end="2026-01-02", config=Config(data_dir=tmp_path)
    )
    metadata = json.loads(sidecar_path(result.path).read_text())
    assert metadata["coverage"]["producer"] == {"data_quality": None, "series": None}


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

    seen: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> Completed:
        seen.update(kwargs)
        return Completed()

    monkeypatch.setattr("ticker_ml.sources.subprocess.run", fake_run)
    from ticker_ml.sources import _run

    with pytest.raises(TickerMLError, match="exited 2: boom"):
        _run(["tickerkit", "BTC"], 5)
    assert seen["stdin"] is subprocess.DEVNULL


def test_signal_frame_requires_fields() -> None:
    from ticker_ml.sources import _signal_frame

    with pytest.raises(DataContractError):
        _signal_frame([{"timestamp": "2026-01-01T00:00:00Z"}])


def test_fetch_signals_rejects_bad_record_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "ticker_ml.sources._run",
        lambda command, timeout: _signals_envelope(
            [{"timestamp": "2026-01-01T00:00:00Z"}], ticker="BTC"
        ),
    )
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    with pytest.raises(DataContractError, match="missing field"):
        fetch_signals("BTC", start="2026-01-01", end="2026-01-02", config=Config(data_dir=tmp_path))
    assert not (tmp_path / "BTC_signals.jsonl").exists()


def test_malformed_history_payload_is_a_contract_error() -> None:
    from ticker_ml.sources import _ohlcv_candles

    with pytest.raises(DataContractError, match="consensus"):
        _ohlcv_candles({"consensus": "not-an-object"}, source="tickerkit")
    with pytest.raises(DataContractError, match="series"):
        _ohlcv_candles({"series": [{"candles": "nope"}]}, source="tickerkit")


def test_fetch_signals_rejects_wrong_ticker_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    record = {
        "ticker": "ETH_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.1,
        "article_count": 2,
        "novelty_flag": False,
    }
    monkeypatch.setattr(
        "ticker_ml.sources._run",
        lambda command, timeout: _signals_envelope([record], ticker="ETH_USD"),
    )
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    with pytest.raises(DataContractError, match="does not match requested ticker"):
        fetch_signals(
            "BTC/USD", start="2026-01-01", end="2026-01-02", config=Config(data_dir=tmp_path)
        )
    assert not (tmp_path / "BTC_USD_signals.jsonl").exists()
    assert not sidecar_path(tmp_path / "BTC_USD_signals.jsonl").exists()


def test_fetch_signals_requests_extended_and_preserves_optional_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []
    record = {
        "ticker": "BTC_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.25,
        "article_count": 3,
        "novelty_flag": True,
        "source_count": 4,
        "sentiment_std": 0.12,
        "scorer_std": 0.05,
    }

    def fake_run(command: list[str], timeout: float) -> str:
        commands.append(command)
        return _signals_envelope([record])

    monkeypatch.setattr("ticker_ml.sources._run", fake_run)
    monkeypatch.setattr("ticker_ml.sources.resolve_news_signals", lambda config: "/fake/tns")
    config = Config(data_dir=tmp_path)
    result = fetch_signals("BTC/USD", start="2026-01-01", end="2026-01-02", config=config)
    assert "--extended" in commands[0]
    assert "--json" in commands[0]
    loaded = load_signals(result.path)
    assert loaded["source_count"].tolist() == [4.0]
    assert loaded["sentiment_std"].tolist() == pytest.approx([0.12])
    assert loaded["scorer_std"].tolist() == pytest.approx([0.05])
    metadata = json.loads(sidecar_path(result.path).read_text())
    assert metadata["ticker"] == "BTC/USD"
    assert metadata["rows"] == 1
    assert metadata["dropped_rows"] == 0
    assert metadata["coverage"]["extended_fields"]["source_count"] is True


def test_fetch_prices_writes_metadata_sidecar_with_producer_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _history_payload()
    payload["consensus"]["coverage"] = {"sources": 3}
    payload["consensus"]["candles"].append(
        {"timestamp": "2026-01-01T02:00:00Z", "open": 2.0, "high": 2.0, "low": 2.0}
    )
    payload["consensus"]["candles"][0]["volume"] = None
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: json.dumps(payload))
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    config = Config(data_dir=tmp_path)
    result = fetch_prices("BTC/USD", timeframe="1h", start="2026-01-01", config=config)
    metadata = json.loads(sidecar_path(result.path).read_text())
    assert metadata["ticker"] == "BTC/USD"
    assert metadata["timeframe"] == "1h"
    assert metadata["input_rows"] == 3
    assert metadata["rows"] == 2
    assert metadata["dropped_rows"] == 1
    assert metadata["missing_cells"]["volume"] == pytest.approx(0.5)
    assert metadata["coverage"]["coverage"] == {"sources": 3}
    assert "command" in metadata and "created_at" in metadata


def test_fetch_prices_sidecar_missing_volume_when_column_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {"consensus": {"candles": [{"timestamp": "2026-01-01T00:00:00Z", "close": 1.0}]}}
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: json.dumps(payload))
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    config = Config(data_dir=tmp_path)
    result = fetch_prices("BTC/USD", timeframe="1h", config=config)
    metadata = json.loads(sidecar_path(result.path).read_text())
    assert metadata["missing_cells"]["volume"] == pytest.approx(1.0)


def test_fetch_prices_sidecar_records_drop_reasons_and_fallback_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {
        "series": [
            {
                "kind": "close",
                "candles": [
                    {"timestamp": "2026-01-01T00:00:00Z", "close": 1.0},
                    {"timestamp": "2026-01-01T00:00:00Z", "close": 2.0},
                    {"timestamp": "2026-01-01T01:00:00Z"},
                    {"timestamp": "not-a-timestamp", "close": 3.0},
                ],
            }
        ]
    }
    monkeypatch.setattr("ticker_ml.sources._run", lambda command, timeout: json.dumps(payload))
    monkeypatch.setattr("ticker_ml.sources.resolve_tickerkit", lambda config: "/fake/tickerkit")
    config = Config(data_dir=tmp_path)
    result = fetch_prices("BTC/USD", timeframe="1h", config=config)
    metadata = json.loads(sidecar_path(result.path).read_text())
    assert metadata["input_rows"] == 4
    assert metadata["rows"] == 1
    assert metadata["dropped_rows"] == 3
    assert metadata["duplicate_rows"] == 1
    assert metadata["invalid_timestamp_rows"] == 1
    assert metadata["invalid_close_rows"] == 1
    assert metadata["candle_source"] == "series[0]"
    assert metadata["candle_series_kind"] == "close"
    for key in (
        "duplicate_rows",
        "invalid_timestamp_rows",
        "invalid_close_rows",
        "candle_source",
        "candle_series_kind",
    ):
        assert metadata["coverage"][key] == metadata[key]


def test_extended_signals_survive_align() -> None:
    import pandas as pd

    record = {
        "ticker": "BTC_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.25,
        "article_count": 3,
        "novelty_flag": True,
        "source_count": 4,
        "sentiment_std": 0.12,
        "scorer_std": 0.05,
    }
    from ticker_ml.data.frames import signals_from_records

    signals = signals_from_records([record], source="test")
    prices = pd.DataFrame(
        {"close": [100.0]}, index=pd.DatetimeIndex(["2026-01-01T00:00:00Z"], name="timestamp")
    )
    frame = align(prices, signals)
    assert frame["source_count"].tolist() == [4.0]
    assert frame["sentiment_std"].tolist() == pytest.approx([0.12])
    assert frame["scorer_std"].tolist() == pytest.approx([0.05])
