"""Scanner tests: feature math, scoring, discovery, orchestration, CLI.

Everything here is offline: the fixtures are synthetic canonical files written
to ``tmp_path`` and read back through the same loader the trainer uses.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ticker_ml.cli import main
from ticker_ml.data.frames import align, save_prices
from ticker_ml.scanner import (
    WEIGHT_PRESETS,
    ScanSpec,
    ScoreWeights,
    TickerInput,
    compute_features,
    discover_tickers,
    run_scan,
    score_features,
)
from ticker_ml.sources import write_signals

START = "2026-01-01T00:00:00Z"


def _prices(
    *,
    bars: int = 240,
    per_bar: float = 0.002,
    volume: float = 1_000_000.0,
    start_price: float = 100.0,
    start: str = START,
) -> pd.DataFrame:
    index = pd.date_range(start, periods=bars, freq="1h", tz="UTC", name="timestamp")
    close = start_price * np.power(1.0 + per_bar, np.arange(bars, dtype=np.float64))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": volume,
        },
        index=index,
    )


def _signals(bars: int, *, sentiment: float = 0.3, start: str = START) -> list[dict[str, object]]:
    index = pd.date_range(start, periods=bars, freq="1h", tz="UTC")
    return [
        {
            "ticker": "TEST_USD",
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "sentiment_score": sentiment,
            "article_count": 2,
            "novelty_flag": False,
        }
        for stamp in index
    ]


def _canonical(
    tmp: Path, label: str, *, bars: int = 240, volume: float = 1e6, signals: bool = True
) -> Path:
    prices = _prices(bars=bars, volume=volume)
    save_prices(prices, tmp / f"{label}_1h_prices.csv")
    if signals:
        write_signals(_signals(bars), tmp / f"{label}_signals.jsonl")
    return tmp


def _features(frame: pd.DataFrame, *, lookback: int = 100, label: str = "TEST"):
    return compute_features(align(frame, None), label=label, lookback=lookback)


def test_features_describe_a_trending_series() -> None:
    features = _features(_prices())
    assert features.bars == 240
    assert features.lookback_bars == 100
    assert features.last_close > 0
    assert features.trend_pct > 10.0
    assert features.median_dollar_volume > 0
    assert features.realized_vol_pct >= 0
    assert features.ohlc_completeness == 1.0
    assert features.news_coverage == 0.0
    assert "no news vectors" in " ".join(features.warnings)


def test_missing_volume_scores_zero_liquidity_and_warns() -> None:
    frame = _prices()
    frame["volume"] = np.nan
    features = _features(frame)
    assert np.isnan(features.median_dollar_volume)
    components = score_features(features, ScoreWeights())
    assert components.liquidity == 0.0
    assert any("volume unavailable" in warning for warning in features.warnings)


def test_news_coverage_tracks_signal_density() -> None:
    prices = _prices(bars=100)
    dense = align(
        prices,
        pd.DataFrame(
            {
                "sentiment_score": [0.2] * 100,
                "article_count": [1] * 100,
                "novelty_flag": [False] * 100,
            },
            index=prices.index,
        ),
    )
    features = compute_features(dense, label="TEST", lookback=100)
    assert features.news_coverage == pytest.approx(1.0)
    assert features.sentiment_intensity == pytest.approx(0.2)


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        ScoreWeights(liquidity=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        ScoreWeights(movement=-0.1, liquidity=0.35)


def test_presets_are_valid_and_normalised() -> None:
    for name, weights in WEIGHT_PRESETS.items():
        assert sum(weights.to_dict().values()) == pytest.approx(1.0), name


def test_score_is_monotone_in_liquidity() -> None:
    low = _features(_prices(volume=10_000.0))
    high = _features(_prices(volume=50_000_000.0))
    assert score_features(high).liquidity > score_features(low).liquidity
    assert score_features(high).total > score_features(low).total


def test_spec_rejects_inverted_windows() -> None:
    with pytest.raises(ValueError, match="min_bars"):
        ScanSpec(lookback=200, min_bars=100)
    with pytest.raises(ValueError, match="reference_bars"):
        ScanSpec(min_bars=200, reference_bars=100)


def test_discover_tickers_ignores_other_timeframes(tmp_path: Path) -> None:
    _canonical(tmp_path, "AAA_USD")
    save_prices(_prices(), tmp_path / "BBB_USD_4h_prices.csv")
    found = discover_tickers(tmp_path, "1h")
    assert [item.label for item in found] == ["AAA_USD"]
    assert found[0].signals is not None


def test_discover_requires_a_data_dir(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="data directory not found"):
        discover_tickers(tmp_path / "nope", "1h")


def test_run_scan_ranks_eligible_first_and_writes_outputs(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD", volume=50_000_000.0)
    _canonical(data, "BBB_USD", bars=20, volume=50_000_000.0)
    out = tmp_path / "scan"
    result = run_scan(
        spec=ScanSpec(lookback=100, min_bars=200),
        data_dir=data,
        out_dir=out,
    )
    assert [rank.label for rank in result.ranks] == ["AAA_USD", "BBB_USD"]
    assert result.ranks[0].eligible is True
    assert result.ranks[1].eligible is False
    assert "only 20 bars" in " ".join(result.ranks[1].reasons)
    assert (out / "scan.json").is_file()
    assert "AAA_USD" in (out / "ranking.csv").read_text()
    payload = json.loads((out / "scan.json").read_text())
    assert payload["eligible"] == 1
    assert payload["ranking"][0]["score"]["total"] > 0


def test_top_limits_the_table_but_not_the_payload(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD", volume=50_000_000.0)
    _canonical(data, "BBB_USD", volume=10_000.0)
    out = tmp_path / "scan"
    result = run_scan(
        spec=ScanSpec(lookback=100, min_bars=200, top=1),
        data_dir=data,
        out_dir=out,
    )
    assert len(result.ranks) == 2
    assert "\n  2 " not in result.table
    payload = json.loads((out / "scan.json").read_text())
    assert len(payload["ranking"]) == 2


def test_run_scan_records_a_bad_file_instead_of_aborting(tmp_path: Path) -> None:
    result = run_scan(
        (TickerInput(label="MISSING", prices=tmp_path / "missing.csv"),),
        spec=ScanSpec(lookback=10, min_bars=10),
        out_dir=tmp_path / "scan",
    )
    assert result.ranks == ()
    assert result.errors[0].label == "MISSING"
    assert "not found" in result.errors[0].message


def test_as_of_cuts_the_frame(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD")
    cut = pd.Timestamp("2026-01-05T00:00:00Z")
    result = run_scan(
        spec=ScanSpec(lookback=48, min_bars=48),
        data_dir=data,
        out_dir=tmp_path / "scan",
        as_of=cut,
    )
    expected = float(_prices().loc[cut, "close"])
    assert result.ranks[0].features.last_close == pytest.approx(expected)
    assert result.ranks[0].features.end == cut


def test_scan_cli_emits_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD")
    code = main(
        [
            "scan",
            "--data-dir",
            str(data),
            "--lookback",
            "48",
            "--min-bars",
            "48",
            "--top",
            "1",
            "--out",
            str(tmp_path / "scan"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scanned"] == 1
    assert payload["ranking"][0]["label"] == "AAA_USD"


def test_scan_cli_rejects_an_unknown_preset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["scan", "--preset", "moon", "--data-dir", str(tmp_path)])
