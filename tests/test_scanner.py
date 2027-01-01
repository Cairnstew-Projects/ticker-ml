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
from ticker_ml.data.frames import align, load_prices, save_prices, sidecar_path
from ticker_ml.scanner import (
    WEIGHT_PRESETS,
    ScanSpec,
    ScoreWeights,
    TickerInput,
    compare_scans,
    compute_features,
    discover_tickers,
    return_correlation,
    run_scan,
    score_features,
    select_shortlist,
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


def test_quote_volume_is_preferred_with_close_times_volume_fallback() -> None:
    prices = _prices(bars=100)
    fallback = compute_features(align(prices, None), label="TEST", lookback=100)
    expected_fallback = float(np.median(prices["close"] * prices["volume"]))
    assert fallback.median_dollar_volume == pytest.approx(expected_fallback)
    quoted_prices = prices.copy()
    quoted_prices["quote_volume"] = 25_000_000.0
    quoted = compute_features(align(quoted_prices, None), label="TEST", lookback=100)
    assert quoted.median_dollar_volume == pytest.approx(25_000_000.0)
    mixed_prices = quoted_prices.copy()
    mixed_prices.loc[mixed_prices.index[::2], "quote_volume"] = np.nan
    expected_mixed = np.where(
        mixed_prices["quote_volume"].isna(),
        mixed_prices["close"] * mixed_prices["volume"],
        mixed_prices["quote_volume"],
    )
    mixed = compute_features(align(mixed_prices, None), label="TEST", lookback=100)
    assert mixed.median_dollar_volume == pytest.approx(float(np.median(expected_mixed)))


def test_missing_volume_scores_zero_liquidity_and_warns() -> None:
    frame = _prices()
    frame["volume"] = np.nan
    features = _features(frame)
    assert np.isnan(features.median_dollar_volume)
    components = score_features(features, ScoreWeights())
    assert components.liquidity == 0.0
    assert any("volume unavailable" in warning for warning in features.warnings)


def test_features_report_extended_news_and_bar_coverage() -> None:
    prices = _prices(bars=100)
    signals = pd.DataFrame(
        {
            "sentiment_score": [0.2] * 100,
            "article_count": [1] * 100,
            "novelty_flag": [False] * 100,
            "source_count": [4] * 100,
            "sentiment_std": [0.15] * 100,
        },
        index=prices.index,
    )
    complete = compute_features(align(prices, signals), label="TEST", lookback=100)
    assert complete.news_breadth == pytest.approx(4.0)
    assert complete.sentiment_disagreement == pytest.approx(0.15)
    assert complete.expected_bars == 100
    assert complete.bar_coverage == pytest.approx(1.0)
    assert complete.max_gap_bars == 1
    assert not any("bar gaps" in warning for warning in complete.warnings)

    sparse_prices = prices.drop(prices.index[10:15])
    sparse = compute_features(align(sparse_prices, None), label="TEST", lookback=100)
    assert sparse.expected_bars == 100
    assert sparse.bar_coverage == pytest.approx(0.95)
    assert sparse.max_gap_bars == 6
    assert any("bar gaps" in warning for warning in sparse.warnings)

    five_field = compute_features(align(prices, None), label="TEST", lookback=100)
    assert np.isnan(five_field.news_breadth)
    assert np.isnan(five_field.sentiment_disagreement)


def test_extended_news_and_gap_fields_reach_scan_outputs(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    prices = _prices(bars=240, volume=50_000_000.0)
    save_prices(prices, data / "AAA_USD_1h_prices.csv")
    records = [
        {
            "ticker": "AAA_USD",
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "sentiment_score": 0.3,
            "article_count": 2,
            "novelty_flag": False,
            "source_count": 3,
            "sentiment_std": 0.2,
        }
        for stamp in prices.index
    ]
    write_signals(records, data / "AAA_USD_signals.jsonl")
    out = tmp_path / "scan"
    run_scan(
        spec=ScanSpec(lookback=100, min_bars=200),
        data_dir=data,
        out_dir=out,
    )
    payload = json.loads((out / "scan.json").read_text())
    features = payload["ranking"][0]["features"]
    assert features["news_breadth"] == pytest.approx(3.0)
    assert features["sentiment_disagreement"] == pytest.approx(0.2)
    assert features["expected_bars"] == 100
    assert features["bar_coverage"] == pytest.approx(1.0)
    assert features["max_gap_bars"] == 1
    header = (out / "ranking.csv").read_text().splitlines()[0].split(",")
    for column in (
        "news_breadth",
        "sentiment_disagreement",
        "expected_bars",
        "bar_coverage",
        "max_gap_bars",
    ):
        assert column in header


def test_scan_json_omits_non_finite_numbers_without_signals(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD", signals=False)
    out = tmp_path / "scan"
    run_scan(
        spec=ScanSpec(lookback=48, min_bars=48),
        data_dir=data,
        out_dir=out,
    )

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    payload = json.loads(
        (out / "scan.json").read_text(),
        parse_constant=reject_constant,
    )
    features = payload["ranking"][0]["features"]
    assert features["news_breadth"] is None
    assert features["sentiment_disagreement"] is None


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


def test_scan_artifacts_embed_sidecar_provenance(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD", signals=False)
    prices_path = data / "AAA_USD_1h_prices.csv"
    sidecar_path(prices_path).write_text(
        json.dumps(
            {
                "ticker": "AAA/USD",
                "timeframe": "1h",
                "command": ["tickerkit", "AAA/USD", "--history", "--json"],
                "input_rows": 250,
                "rows": 240,
                "dropped_rows": 10,
                "duplicate_rows": 10,
                "missing_cells": {"volume": 0.0},
                "candle_source": "consensus",
                "candle_series_kind": "ohlcv",
                "coverage": {"fields": {"close": 1.0}},
            }
        )
    )
    out = tmp_path / "scan"
    run_scan(spec=ScanSpec(lookback=48, min_bars=48), data_dir=data, out_dir=out)
    payload = json.loads((out / "scan.json").read_text())
    rank = payload["ranking"][0]
    meta = rank["prices_meta"]
    assert meta["rows"] == 240
    assert meta["dropped_rows"] == 10
    assert meta["candle_source"] == "consensus"
    assert meta["missing_cells"] == {"volume": 0.0}
    assert meta["source"] == str(prices_path)
    assert rank["signals_meta"] is None


def test_malformed_sidecar_warns_instead_of_silently_defaulting(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD", signals=False)
    sidecar_path(data / "AAA_USD_1h_prices.csv").write_text("{not json}\n")
    out = tmp_path / "scan"
    result = run_scan(spec=ScanSpec(lookback=48, min_bars=48), data_dir=data, out_dir=out)
    assert result.errors == ()
    rank = result.ranks[0]
    assert rank.prices_meta is None
    assert any("prices sidecar unreadable" in warning for warning in rank.features.warnings)
    payload = json.loads((out / "scan.json").read_text())
    assert payload["ranking"][0]["prices_meta"] is None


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


def _wave_prices(bars: int, *, phase: float = 0.0, period: float = 17.0) -> pd.DataFrame:
    """Deterministic oscillating series with non-zero return variance."""
    index = pd.date_range(START, periods=bars, freq="1h", tz="UTC", name="timestamp")
    steps = 0.0005 + 0.01 * np.sin((np.arange(bars, dtype=np.float64) + phase) / period)
    close = 100.0 * np.exp(np.cumsum(steps))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1_000_000.0,
        },
        index=index,
    )


def test_spec_validates_new_knobs() -> None:
    with pytest.raises(ValueError, match="windows"):
        ScanSpec(windows=0)
    with pytest.raises(ValueError, match="shortlist"):
        ScanSpec(shortlist=0)
    with pytest.raises(ValueError, match="max_correlation"):
        ScanSpec(max_correlation=1.5)
    with pytest.raises(ValueError, match="max_stale"):
        ScanSpec(max_stale="0h")
    with pytest.raises(ValueError, match="min_news_coverage"):
        ScanSpec(min_news_coverage=1.5)
    with pytest.raises(ValueError, match="finite"):
        ScanSpec(min_news_coverage=float("nan"))


def test_news_profile_requires_observed_news_coverage(tmp_path: Path) -> None:
    missing = _canonical(tmp_path / "no-signals", "AAA_USD", signals=False)
    prices = load_prices(missing / "AAA_USD_1h_prices.csv")
    as_of = prices.index[-1].isoformat()
    skipped = run_scan(
        spec=ScanSpec.from_profile("news"),
        data_dir=missing,
        out_dir=tmp_path / "scan-missing",
        as_of=as_of,
    )
    rank = skipped.ranks[0]
    assert rank.eligible is False
    assert "news coverage 0% below floor 5%" in " ".join(rank.reasons)

    complete = _canonical(tmp_path / "with-signals", "AAA_USD", signals=True)
    eligible = run_scan(
        spec=ScanSpec.from_profile("news"),
        data_dir=complete,
        out_dir=tmp_path / "scan-complete",
        as_of=as_of,
    )
    assert eligible.ranks[0].eligible is True
    assert eligible.ranks[0].features.news_coverage == pytest.approx(1.0)


def test_freshness_gate_marks_stale_tickers_ineligible(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD")
    as_of = "2026-02-01T00:00:00Z"
    stale = run_scan(
        spec=ScanSpec(lookback=48, min_bars=48, max_stale="48h"),
        data_dir=data,
        out_dir=tmp_path / "stale",
        as_of=as_of,
    )
    assert stale.ranks[0].eligible is False
    assert "max stale" in " ".join(stale.ranks[0].reasons)
    fresh = run_scan(
        spec=ScanSpec(lookback=48, min_bars=48, max_stale="60d"),
        data_dir=data,
        out_dir=tmp_path / "fresh",
        as_of=as_of,
    )
    assert fresh.ranks[0].eligible is True


def test_window_stability_reports_spread(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD", bars=600)
    out = tmp_path / "scan"
    result = run_scan(
        spec=ScanSpec(lookback=48, min_bars=48, windows=3),
        data_dir=data,
        out_dir=out,
    )
    stability = result.ranks[0].stability
    assert stability is not None
    assert stability.windows == 3
    assert stability.std >= 0.0
    assert "stab" in result.table
    payload = json.loads((out / "scan.json").read_text())
    assert payload["ranking"][0]["stability"]["windows"] == 3
    assert "score_std" in (out / "ranking.csv").read_text()


def test_return_correlation_aligns_timestamps_and_handles_missing() -> None:
    index = pd.date_range(START, periods=20, freq="1h", tz="UTC")
    left = pd.Series(np.linspace(-1.0, 1.0, 20), index=index)
    assert return_correlation(left, left) == pytest.approx(1.0)
    assert return_correlation(left, -left) == pytest.approx(-1.0)
    disjoint = pd.Series(np.linspace(-1.0, 1.0, 20), index=index + pd.Timedelta(days=10))
    assert np.isnan(return_correlation(left, disjoint))


def test_select_shortlist_skips_correlated_candidates() -> None:
    index = pd.date_range(START, periods=50, freq="1h", tz="UTC")
    base = pd.Series(np.sin(np.arange(50) / 3.0), index=index)
    other = pd.Series(np.cos(np.arange(50) / 7.0), index=index)
    selection = select_shortlist(
        ["AAA", "BBB", "CCC"],
        {"AAA": base, "BBB": base * 2.0, "CCC": other},
        limit=3,
        max_correlation=0.8,
    )
    assert selection.labels[0] == "AAA"
    assert "BBB" not in selection.labels
    assert selection.excluded[0].label == "BBB"
    assert selection.excluded[0].correlated_with == "AAA"
    assert selection.excluded[0].correlation == pytest.approx(1.0)


def test_run_scan_writes_diversified_shortlist(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for label, phase, period in [
        ("AAA_USD", 0.0, 17.0),
        ("BBB_USD", 0.0, 17.0),
        ("CCC_USD", 5.0, 9.0),
    ]:
        save_prices(_wave_prices(400, phase=phase, period=period), data / f"{label}_1h_prices.csv")
    out = tmp_path / "scan"
    result = run_scan(
        spec=ScanSpec(lookback=96, min_bars=200, shortlist=2, max_correlation=0.5),
        data_dir=data,
        out_dir=out,
    )
    assert len(result.shortlist.labels) == 2
    assert "AAA_USD" in result.shortlist.labels or "BBB_USD" in result.shortlist.labels
    assert "CCC_USD" in result.shortlist.labels
    assert any(item.label in {"AAA_USD", "BBB_USD"} for item in result.shortlist.excluded)
    shortlist = json.loads((out / "shortlist.json").read_text())
    assert shortlist["labels"] == list(result.shortlist.labels)
    assert (out / "shortlist.txt").read_text().splitlines() == list(result.shortlist.labels)
    payload = json.loads((out / "scan.json").read_text())
    assert payload["shortlist"]["limit"] == 2


def test_compare_scans_reports_movement_and_entrants(tmp_path: Path) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    before.mkdir()
    after.mkdir()
    (before / "scan.json").write_text(
        json.dumps(
            {
                "created_at": "2026-01-01T00:00:00+00:00",
                "ranking": [
                    {"label": "AAA", "eligible": True, "score": {"total": 70.0}, "reasons": []},
                    {"label": "BBB", "eligible": True, "score": {"total": 60.0}, "reasons": []},
                    {"label": "CCC", "eligible": True, "score": {"total": 50.0}, "reasons": []},
                ],
            }
        )
    )
    (after / "scan.json").write_text(
        json.dumps(
            {
                "created_at": "2026-02-01T00:00:00+00:00",
                "ranking": [
                    {"label": "BBB", "eligible": True, "score": {"total": 75.0}, "reasons": []},
                    {"label": "DDD", "eligible": True, "score": {"total": 65.0}, "reasons": []},
                    {"label": "AAA", "eligible": False, "score": {"total": 40.0}, "reasons": ["x"]},
                ],
            }
        )
    )
    comparison = compare_scans(tmp_path / "before", tmp_path / "after")
    by_label = {change.label: change for change in comparison.changes}
    assert by_label["BBB"].status == "up"
    assert by_label["BBB"].rank_delta == 1
    assert by_label["BBB"].score_delta == pytest.approx(15.0)
    assert by_label["DDD"].status == "new"
    assert by_label["AAA"].status == "ineligible"
    assert by_label["CCC"].status == "gone"
    assert "new" in comparison.table


def test_scan_diff_cli_emits_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    before.mkdir()
    after.mkdir()
    payload = {
        "ranking": [{"label": "AAA", "eligible": True, "score": {"total": 50.0}, "reasons": []}]
    }
    (before / "scan.json").write_text(json.dumps(payload))
    (after / "scan.json").write_text(json.dumps(payload))
    code = main(["scan-diff", str(before), str(after), "--json"])
    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["changes"][0]["status"] == "same"


def test_compare_rejects_malformed_score(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    before = tmp_path / "before"
    before.mkdir()
    (before / "scan.json").write_text(json.dumps({"ranking": [{"label": "AAA", "score": 5}]}))
    with pytest.raises(TickerMLError, match="score is not an object"):
        compare_scans(before, before)


def test_compare_rejects_missing_score_and_non_list_reasons(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    before = tmp_path / "before"
    before.mkdir()
    cases = (
        ({"ranking": [{"label": "AAA"}]}, "score is not an object"),
        ({"ranking": [{"label": "AAA", "score": {}}]}, "no numeric score"),
        (
            {"ranking": [{"label": "AAA", "score": {"total": 1.0}, "reasons": ""}]},
            "reasons is not a list",
        ),
    )
    for payload, message in cases:
        (before / "scan.json").write_text(json.dumps(payload))
        with pytest.raises(TickerMLError, match=message):
            compare_scans(before, before)


def test_run_scan_records_missing_supplied_signals_file(tmp_path: Path) -> None:
    prices = save_prices(_prices(), tmp_path / "AAA_USD_1h_prices.csv")
    result = run_scan(
        (
            TickerInput(
                label="AAA_USD",
                prices=prices,
                signals=tmp_path / "missing_signals.jsonl",
            ),
        ),
        spec=ScanSpec(lookback=48, min_bars=48),
        out_dir=tmp_path / "scan",
    )
    assert result.ranks == ()
    assert "signals file not found" in result.errors[0].message


def test_compare_rejects_overflowing_score(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    before = tmp_path / "before"
    before.mkdir()
    (before / "scan.json").write_text(
        json.dumps({"ranking": [{"label": "AAA", "score": {"total": 10**400}}]})
    )
    with pytest.raises(TickerMLError, match="non-numeric score"):
        compare_scans(before, before)


def test_compare_rejects_unreadable_scan_file(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    before = tmp_path / "before"
    before.mkdir()
    (before / "scan.json").write_bytes(b"\xff\xfe")
    with pytest.raises(TickerMLError, match="invalid JSON"):
        compare_scans(before, before)


def test_compare_rejects_malformed_ranking_rows(tmp_path: Path) -> None:
    from ticker_ml.errors import TickerMLError

    before = tmp_path / "before"
    before.mkdir()
    cases = (
        ({"label": "AAA", "eligible": "false", "score": {"total": 1.0}}, "not a boolean"),
        ({"label": "AAA", "score": {"total": float("nan")}}, "non-finite score"),
        (
            {
                "ranking": [
                    {"label": "AAA", "score": {"total": 1.0}},
                    {"label": "AAA", "score": {"total": 2.0}},
                ]
            },
            "duplicate ranking label",
        ),
    )
    for payload, message in cases:
        if "ranking" not in payload:
            payload = {"ranking": [payload]}
        (before / "scan.json").write_text(json.dumps(payload, allow_nan=True))
        with pytest.raises(TickerMLError, match=message):
            compare_scans(before, before)


def test_scan_outputs_keep_as_of_quality_context_and_shortlist_context(tmp_path: Path) -> None:
    data = _canonical(tmp_path / "data", "AAA_USD")
    out = tmp_path / "scan"
    as_of = "2026-01-05T00:00:00Z"
    result = run_scan(
        spec=ScanSpec(
            profile="balanced",
            lookback=48,
            min_bars=48,
            reference_bars=720,
            shortlist=1,
        ),
        data_dir=data,
        out_dir=out,
        as_of=as_of,
    )
    assert result.as_of == as_of
    payload = json.loads((out / "scan.json").read_text())
    assert payload["as_of"] == as_of
    assert payload["signals_present"]["AAA_USD"] is True
    shortlist = json.loads((out / "shortlist.json").read_text())
    assert shortlist["as_of"] == as_of
    assert shortlist["profile"] == "balanced"
    assert shortlist["timeframe"] == "1h"
    assert shortlist["scores"]["AAA_USD"] == pytest.approx(result.ranks[0].score.total)
    csv_text = (out / "ranking.csv").read_text()
    for column in ("start", "end", "lookback_bars", "warnings", "signals"):
        assert column in csv_text.splitlines()[0].split(",")
