from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ticker_ml.data.frames import (
    align,
    infer_frequency,
    load_prices,
    load_signals,
    save_prices,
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


def test_align_without_signals_neutral_and_flagged() -> None:
    prices = _prices(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], [1.0, 2.0])
    frame = align(prices, None)
    assert frame["signals_missing"].tolist() == [1.0, 1.0]
    assert frame["sentiment_score"].tolist() == [0.0, 0.0]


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


def test_signals_reject_non_numeric_and_non_boolean_fields(tmp_path: Path) -> None:
    base = {
        "ticker": "BTC_USD",
        "timestamp": "2026-01-01T00:00:00Z",
        "sentiment_score": 0.1,
        "article_count": 1,
        "novelty_flag": False,
    }
    bad_score = tmp_path / "bad_score.jsonl"
    bad_score.write_text(json.dumps({**base, "sentiment_score": "high"}) + "\n")
    with pytest.raises(DataContractError, match="sentiment_score"):
        load_signals(bad_score)
    bad_flag = tmp_path / "bad_flag.jsonl"
    bad_flag.write_text(json.dumps({**base, "novelty_flag": "false"}) + "\n")
    with pytest.raises(DataContractError, match="novelty_flag"):
        load_signals(bad_flag)
    huge_score = tmp_path / "huge_score.jsonl"
    huge_score.write_text(json.dumps({**base, "sentiment_score": 10**400}) + "\n")
    with pytest.raises(DataContractError, match="sentiment_score"):
        load_signals(huge_score)
