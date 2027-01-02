from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ticker_ml.data.frames import (
    align,
    infer_frequency,
    load_prices,
    load_sidecar,
    load_signals,
    save_prices,
    sidecar_path,
    sidecar_summary,
    write_signals,
)
from ticker_ml.errors import DataContractError


def _prices(index: list[str], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1.0] * len(closes),
        },
        index=pd.DatetimeIndex(index, name="timestamp"),
    )


def _signal(index: str, score: float, count: int, novelty: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sentiment_score": [score],
            "article_count": [count],
            "novelty_flag": [novelty],
        },
        index=pd.DatetimeIndex([index], name="timestamp"),
    )


def test_prices_round_trip(tmp_path: Path) -> None:
    frame = _prices(
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
        [10.0, 11.0],
    )
    path = save_prices(frame, tmp_path / "prices.csv")
    loaded = load_prices(path)
    assert list(loaded.columns) == ["open", "high", "low", "close", "volume"]
    assert loaded["close"].tolist() == [10.0, 11.0]
    assert str(loaded.index.tz) == "UTC"


def test_load_prices_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("timestamp,volume\n2026-01-01T00:00:00Z,1\n")
    with pytest.raises(DataContractError):
        load_prices(path)


def test_optional_price_columns_round_trip(tmp_path: Path) -> None:
    frame = _prices(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], [10.0, 11.0])
    frame["quote_volume"] = [1234.5, 2345.5]
    frame["trade_count"] = [12.0, 34.0]
    path = save_prices(frame, tmp_path / "prices.csv")
    loaded = load_prices(path)
    assert loaded["quote_volume"].tolist() == [1234.5, 2345.5]
    assert loaded["trade_count"].tolist() == [12.0, 34.0]
    core_only = _prices(["2026-01-01T00:00:00Z"], [10.0])
    loaded_core = load_prices(save_prices(core_only, tmp_path / "core.csv"))
    assert list(loaded_core.columns) == ["open", "high", "low", "close", "volume"]


def test_signals_round_trip(tmp_path: Path) -> None:
    records = [
        {
            "ticker": "BTC_USD",
            "timestamp": "2026-01-01T00:00:00Z",
            "sentiment_score": 0.25,
            "article_count": 4,
            "novelty_flag": True,
        },
        {
            "ticker": "BTC_USD",
            "timestamp": "2026-01-01T01:00:00Z",
            "sentiment_score": -0.5,
            "article_count": 1,
            "novelty_flag": False,
        },
    ]
    path = write_signals(records, tmp_path / "signals.jsonl")
    loaded = load_signals(path)
    assert loaded["sentiment_score"].tolist() == [0.25, -0.5]
    assert loaded.attrs["ticker"] == "BTC_USD"
    assert loaded.index[0] == pd.Timestamp("2026-01-01T00:00:00Z")


def test_load_signals_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "signals.jsonl"
    path.write_text("{not json}\n")
    with pytest.raises(DataContractError):
        load_signals(path)


def test_load_signals_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "signals.jsonl"
    path.write_bytes(b"\xff\xfe\n")
    with pytest.raises(DataContractError, match="readable UTF-8"):
        load_signals(path)


def test_align_aggregates_and_marks_missing() -> None:
    prices = _prices(
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
        [100.0, 101.0, 102.0],
    )
    # Two headlines in hour 0, one in hour 2; hour 1 has none.
    signals = pd.concat(
        [
            _signal("2026-01-01T00:10:00Z", 0.2, 1, False),
            _signal("2026-01-01T00:40:00Z", 0.4, 2, True),
            _signal("2026-01-01T02:30:00Z", -0.6, 3, True),
        ]
    )
    frame = align(prices, signals)
    assert frame["sentiment_score"].tolist() == pytest.approx([0.3, 0.0, -0.6])
    assert frame["article_count"].tolist() == pytest.approx([3.0, 0.0, 3.0])
    assert frame["novelty_flag"].tolist() == pytest.approx([1.0, 0.0, 1.0])
    assert frame["signals_missing"].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert frame["close_return"].iloc[0] == 0.0
    assert frame["close_return"].iloc[1] == pytest.approx(0.01)


def test_align_close_volatility_is_trailing_and_causal() -> None:
    index = list(
        pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    closes = [100.0 + (i % 5) * (1.0 if i % 2 else -0.5) + i * 0.3 for i in range(30)]
    prices = _prices(index, closes)
    frame = align(prices, None)
    returns = frame["close_return"].to_numpy()

    assert frame["close_volatility"].iloc[:23].tolist() == pytest.approx([0.0] * 23)
    assert frame["close_volatility"].iloc[23] > 0.0
    assert frame["close_volatility"].iloc[-1] == pytest.approx(float(np.std(returns[-24:], ddof=0)))
    truncated = align(prices.iloc[:15], None)
    assert truncated["close_volatility"].tolist() == pytest.approx(
        frame["close_volatility"].iloc[:15].tolist()
    )


def test_align_price_features_are_causal() -> None:
    index = list(
        pd.date_range("2026-01-01", periods=40, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    closes = [100.0 + i * 0.5 + (i % 7) * 0.25 for i in range(40)]
    prices = pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [10.0 + (i % 5) * 3.0 for i in range(40)],
        },
        index=pd.DatetimeIndex(index, name="timestamp"),
    )
    frame = align(prices, None)
    truncated = align(prices.iloc[:25], None)
    for column in (
        "close_log_return",
        "close_volatility",
        "close_volatility_168",
        "close_ewma_volatility",
        "close_momentum_24",
        "close_rsi_14",
        "volume_zscore_24",
        "bar_range",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
    ):
        assert truncated[column].tolist() == pytest.approx(frame[column].iloc[:25].tolist())
    assert frame["close_log_return"].iloc[0] == 0.0
    assert frame["close_log_return"].iloc[1] == pytest.approx(np.log(closes[1] / closes[0]))
    expected_day = pd.DatetimeIndex(index).dayofweek.to_numpy(dtype=np.float64)
    assert frame["day_sin"].to_numpy() == pytest.approx(np.sin(2.0 * np.pi * expected_day / 7.0))
    assert frame["day_cos"].to_numpy() == pytest.approx(np.cos(2.0 * np.pi * expected_day / 7.0))
    assert frame["close_momentum_24"].iloc[:24].tolist() == pytest.approx([0.0] * 24)
    assert frame["close_momentum_24"].iloc[-1] == pytest.approx(
        frame["close"].iloc[-1] / frame["close"].iloc[-25] - 1.0
    )
    assert frame["bar_range"].iloc[0] == pytest.approx(2.0 / closes[0])
    assert frame["hour_sin"].iloc[0] == pytest.approx(0.0)
    assert frame["hour_cos"].iloc[0] == pytest.approx(1.0)
    # Missing volume/high/low stay neutral rather than NaN.
    close_only = prices.loc[:, ["close"]]
    neutral = align(close_only, None)
    assert neutral["volume_zscore_24"].tolist() == pytest.approx([0.0] * 40)
    assert neutral["bar_range"].tolist() == pytest.approx([0.0] * 40)


def test_align_rsi_is_bounded_and_handles_extremes() -> None:
    index = list(
        pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    rising = align(_prices(index, [100.0 + i for i in range(30)]), None)["close_rsi_14"]
    assert rising.iloc[:14].tolist() == pytest.approx([50.0] * 14)
    assert rising.iloc[14:].tolist() == pytest.approx([100.0] * 16)
    assert ((rising >= 0.0) & (rising <= 100.0)).all()

    flat = align(_prices(index, [100.0] * 30), None)["close_rsi_14"]
    assert flat.tolist() == pytest.approx([50.0] * 30)

    falling = align(_prices(index, [100.0 - i for i in range(30)]), None)["close_rsi_14"]
    assert falling.iloc[14:].tolist() == pytest.approx([0.0] * 16)

    closes = [100.0 + (i % 3) + 0.1 * i for i in range(30)]
    mixed = align(_prices(index, closes), None)["close_rsi_14"]
    deltas = np.diff(closes[-15:])
    avg_gain = float(np.mean(np.clip(deltas, 0.0, None)))
    avg_loss = float(np.mean(np.clip(-deltas, 0.0, None)))
    expected = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    assert mixed.iloc[-1] == pytest.approx(expected)


def test_align_without_signals_neutral_and_flagged() -> None:
    prices = _prices(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], [1.0, 2.0])
    frame = align(prices, None)
    assert frame["signals_missing"].tolist() == [1.0, 1.0]
    assert frame["sentiment_score"].tolist() == [0.0, 0.0]


def test_align_missing_input_flags_stay_distinct_from_zero_values() -> None:
    prices = _prices(
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
        [100.0, 101.0, 102.0],
    )
    prices.loc[prices.index[0], "volume"] = np.nan
    prices.loc[prices.index[1], "high"] = np.nan
    prices.loc[prices.index[2], "low"] = np.nan
    frame = align(prices, None)
    assert frame["volume_missing"].tolist() == [1.0, 0.0, 0.0]
    assert frame["ohlc_missing"].tolist() == [0.0, 1.0, 1.0]
    # Derived feature values remain the neutral zeros documented by the contract.
    assert frame["volume_zscore_24"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert frame["bar_range"].iloc[0] == 0.0
    assert frame["bar_range"].iloc[1] == 0.0


def test_align_fills_extended_signal_fields_on_missing_buckets() -> None:
    prices = _prices(
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
        [100.0, 101.0, 102.0],
    )
    signals = pd.DataFrame(
        {
            "sentiment_score": [0.2],
            "article_count": [1],
            "novelty_flag": [False],
            "source_count": [4.0],
            "sentiment_std": [0.1],
            "scorer_std": [0.05],
        },
        index=pd.DatetimeIndex(["2026-01-01T00:00:00Z"], name="timestamp"),
    )
    filled = align(prices, signals)
    assert filled["source_count"].tolist() == pytest.approx([4.0, 0.0, 0.0])
    assert filled["sentiment_std"].tolist() == pytest.approx([0.1, 0.0, 0.0])
    assert filled["scorer_std"].tolist() == pytest.approx([0.05, 0.0, 0.0])
    assert filled["signals_missing"].tolist() == pytest.approx([0.0, 1.0, 1.0])

    raw = align(prices, signals, fill_missing_signals=False)
    assert np.isnan(raw["source_count"].iloc[1])
    assert np.isnan(raw["sentiment_std"].iloc[1])
    assert np.isnan(raw["scorer_std"].iloc[1])


def test_align_fill_missing_signals_false_keeps_raw_join() -> None:
    prices = _prices(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], [10.0, 11.0])
    signals = _signal("2026-01-01T01:30:00Z", 0.4, 2, True)
    filled = align(prices, signals)
    raw = align(prices, signals, fill_missing_signals=False)
    assert filled["signals_missing"].tolist() == [1.0, 0.0]
    assert filled["sentiment_score"].tolist() == pytest.approx([0.0, 0.4])
    assert raw["signals_missing"].tolist() == [1.0, 0.0]
    assert np.isnan(raw["sentiment_score"].iloc[0])
    assert raw["sentiment_score"].iloc[1] == pytest.approx(0.4)
    assert np.isnan(raw["article_count"].iloc[0])
    no_signals = align(prices, None, fill_missing_signals=False)
    assert np.isnan(no_signals["sentiment_score"]).all()
    assert no_signals["signals_missing"].tolist() == [1.0, 1.0]


def test_sidecar_summary_reads_and_rejects_malformed_metadata(tmp_path: Path) -> None:
    prices = tmp_path / "AAA_USD_1h_prices.csv"
    save_prices(_prices(["2026-01-01T00:00:00Z"], [10.0]), prices)
    assert load_sidecar(prices) is None
    assert sidecar_summary(prices) is None
    meta = {
        "ticker": "AAA/USD",
        "timeframe": "1h",
        "command": ["tickerkit", "AAA/USD", "--history"],
        "rows": 1,
        "dropped_rows": 0,
        "missing_cells": {"volume": 0.0},
        "candle_source": "consensus",
        "coverage": {"fields": {"close": 1.0}},
    }
    sidecar_path(prices).write_text(json.dumps(meta))
    summary = sidecar_summary(prices)
    assert summary is not None
    assert summary["rows"] == 1
    assert summary["missing_cells"] == {"volume": 0.0}
    assert summary["candle_source"] == "consensus"
    assert summary["source"] == str(prices)
    sidecar_path(prices).write_text("{not json}\n")
    with pytest.raises(DataContractError, match="sidecar"):
        sidecar_summary(prices)
    sidecar_path(prices).write_text("[]\n")
    with pytest.raises(DataContractError, match="JSON object"):
        sidecar_summary(prices)


def test_align_deduplicates_bar_timestamps() -> None:
    index = pd.DatetimeIndex(
        ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
        name="timestamp",
    )
    prices = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=index)
    frame = align(prices, None)
    assert frame["close"].tolist() == [2.0, 3.0]


def test_infer_frequency() -> None:
    assert infer_frequency(pd.DatetimeIndex(["2026-01-01T00:00Z", "2026-01-01T01:00Z"])) == "1h"
    assert infer_frequency(pd.DatetimeIndex(["2026-01-01", "2026-01-02"])) == "1d"
    assert infer_frequency(pd.DatetimeIndex(["2026-01-01T00:00Z"])) == "1h"
    assert infer_frequency(pd.DatetimeIndex([])) == "1h"


def test_align_rejects_empty() -> None:
    with pytest.raises(DataContractError):
        align(pd.DataFrame({"close": []}), None)


def test_signals_missing_field(tmp_path: Path) -> None:
    path = tmp_path / "signals.jsonl"
    path.write_text(json.dumps({"ticker": "BTC", "timestamp": "2026-01-01T00:00:00Z"}) + "\n")
    with pytest.raises(DataContractError):
        load_signals(path)


def test_write_signals_rejects_missing_fields(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match="missing field"):
        write_signals([{"ticker": "BTC"}], tmp_path / "signals.jsonl")


def test_load_signals_validates_types_ranges_and_locations(tmp_path: Path) -> None:
    base = {
        "ticker": "BTC_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.25,
        "article_count": 2,
        "novelty_flag": False,
    }
    bad_records = (
        {**base, "novelty_flag": "false"},
        {**base, "sentiment_score": "not-a-number"},
        {**base, "sentiment_score": 1.5},
        {**base, "article_count": -1},
        {**base, "timestamp": "not-a-timestamp"},
    )
    for position, record in enumerate(bad_records, start=1):
        path = tmp_path / f"bad-{position}.jsonl"
        path.write_text(json.dumps(record) + "\n")
        with pytest.raises(DataContractError, match="record 1"):
            load_signals(path)


def test_load_signals_preserves_duplicate_timestamps_for_align(tmp_path: Path) -> None:
    records = [
        {
            "ticker": "BTC_USD",
            "timestamp": "2026-01-01T00:00:00Z",
            "sentiment_score": 0.2,
            "article_count": 1,
            "novelty_flag": False,
        },
        {
            "ticker": "BTC_USD",
            "timestamp": "2026-01-01T00:00:00Z",
            "sentiment_score": 0.4,
            "article_count": 2,
            "novelty_flag": True,
        },
    ]
    path = write_signals(records, tmp_path / "signals.jsonl")
    loaded = load_signals(path)
    assert len(loaded) == 2
    prices = _prices(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], [100.0, 101.0])
    frame = align(prices, loaded)
    assert frame["sentiment_score"].tolist() == pytest.approx([0.3, 0.0])
    assert frame["article_count"].tolist() == pytest.approx([3.0, 0.0])
    assert frame["novelty_flag"].tolist() == pytest.approx([1.0, 0.0])
