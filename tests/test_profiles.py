"""Scanner profile registry, ScanSpec resolution, and CLI coverage (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ticker_ml.cli import main
from ticker_ml.data.frames import save_prices
from ticker_ml.scanner import (
    SCAN_PROFILES,
    WEIGHT_PRESETS,
    ScanProfile,
    ScanSpec,
    ScoreWeights,
    profile_for,
    run_scan,
)
from ticker_ml.sources import write_signals


def _prices(bars: int = 240) -> pd.DataFrame:
    index = pd.date_range("2026-01-01T00:00:00Z", periods=bars, freq="1h", tz="UTC")
    close = 100.0 * np.power(1.001, np.arange(bars, dtype=np.float64))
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


def _data(tmp_path: Path, bars: int = 240) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    save_prices(_prices(bars), data / "AAA_USD_1h_prices.csv")
    return data


def _wave_frame(
    bars: int,
    *,
    phase: float,
    period: float,
    volume: float = 5_000_000.0,
    start: str = "2026-01-01T00:00:00Z",
) -> pd.DataFrame:
    index = pd.date_range(start, periods=bars, freq="1h", tz="UTC", name="timestamp")
    steps = 0.0002 + 0.01 * np.sin((np.arange(bars, dtype=np.float64) + phase) / period)
    close = 100.0 * np.exp(np.cumsum(steps))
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


def _universe(tmp_path: Path, bars: int = 1100) -> tuple[Path, str]:
    """Three tickers long enough for every profile, with signals and varied volume."""
    data = tmp_path / "universe"
    data.mkdir()
    specs = [
        ("AAA_USD", 0.0, 17.0, 5_000_000.0),
        ("BBB_USD", 0.0, 17.0, 5_000_000.0),
        ("CCC_USD", 5.0, 9.0, 5_000_000.0),
    ]
    for label, phase, period, volume in specs:
        frame = _wave_frame(bars, phase=phase, period=period, volume=volume)
        save_prices(frame, data / f"{label}_1h_prices.csv")
        records = [
            {
                "ticker": label,
                "timestamp": stamp.isoformat().replace("+00:00", "Z"),
                "sentiment_score": 0.3,
                "article_count": 2,
                "novelty_flag": False,
            }
            for stamp in frame.index
        ]
        write_signals(records, data / f"{label}_signals.jsonl")
    as_of = _wave_frame(bars, phase=0.0, period=17.0).index[-1].isoformat()
    return data, as_of


@pytest.fixture(scope="module")
def full_universe(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    return _universe(tmp_path_factory.mktemp("universe"))


@pytest.fixture(scope="module")
def gate_universe(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("gates")
    data = root / "data"
    data.mkdir()
    high = _wave_frame(1100, phase=0.0, period=17.0, volume=5_000_000.0)
    low = _wave_frame(1100, phase=5.0, period=9.0, volume=1.0)
    save_prices(high, data / "HIGH_USD_1h_prices.csv")
    save_prices(low, data / "LOW_USD_1h_prices.csv")
    for label, frame in (("HIGH_USD", high), ("LOW_USD", low)):
        records = [
            {
                "ticker": label,
                "timestamp": stamp.isoformat().replace("+00:00", "Z"),
                "sentiment_score": 0.2,
                "article_count": 1,
                "novelty_flag": False,
            }
            for stamp in frame.index
        ]
        write_signals(records, data / f"{label}_signals.jsonl")
    return data, high.index[-1].isoformat()


def test_profiles_are_valid_and_include_legacy_presets() -> None:
    assert len(SCAN_PROFILES) >= 12
    for name, profile in SCAN_PROFILES.items():
        assert profile.name == name
        assert profile.strategy
        assert profile.description
        assert sum(profile.weights.to_dict().values()) == pytest.approx(1.0)
        assert profile_for(name) is profile
    for name in WEIGHT_PRESETS:
        assert name in SCAN_PROFILES
        assert SCAN_PROFILES[name].weights == WEIGHT_PRESETS[name]


def test_profile_lookup_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="choose from"):
        profile_for("moon")


def test_profile_validation_rejects_bad_fields() -> None:
    base = {
        "name": "x",
        "strategy": "test",
        "description": "test profile",
        "weights": ScoreWeights(),
    }
    with pytest.raises(ValueError, match="min_bars"):
        ScanProfile(**base, lookback=50, min_bars=20, reference_bars=100)
    with pytest.raises(ValueError, match="reference_bars"):
        ScanProfile(**base, lookback=50, min_bars=50, reference_bars=20)
    with pytest.raises(ValueError, match="windows"):
        ScanProfile(**base, windows=0)
    with pytest.raises(ValueError, match="max_stale"):
        ScanProfile(**base, max_stale="0h")
    with pytest.raises(ValueError, match="max_correlation"):
        ScanProfile(**base, max_correlation=2.0)
    with pytest.raises(ValueError, match="min_dollar_volume"):
        ScanProfile(**base, min_dollar_volume=-1.0)
    with pytest.raises(ValueError, match="min_dollar_volume"):
        ScanProfile(**base, min_dollar_volume=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ScoreWeights(liquidity=float("nan"))


def test_every_profile_builds_a_spec() -> None:
    for name, profile in SCAN_PROFILES.items():
        spec = ScanSpec.from_profile(name)
        assert spec.profile == name
        assert spec.weights == profile.weights
        assert spec.lookback == profile.lookback
        assert spec.min_bars == profile.min_bars
        assert spec.reference_bars == profile.reference_bars
        assert spec.windows == profile.windows
        assert spec.shortlist == profile.shortlist
        assert spec.max_correlation == profile.max_correlation
        assert spec.min_dollar_volume == profile.min_dollar_volume


def test_spec_from_profile_applies_overrides_and_clears_nulls() -> None:
    profile = SCAN_PROFILES["trend_following"]
    spec = ScanSpec.from_profile("trend_following", lookback=48, min_bars=48, top=3)
    assert spec.profile == "trend_following"
    assert spec.lookback == 48
    assert spec.min_bars == 48
    assert spec.top == 3
    assert spec.windows == profile.windows
    assert spec.max_stale == pd.Timedelta("72h")
    assert spec.to_dict()["profile"] == "trend_following"

    cleared = ScanSpec.from_profile("liquid", min_dollar_volume=None, max_stale=None)
    assert cleared.min_dollar_volume is None
    assert cleared.max_stale is None
    with pytest.raises(TypeError, match="unknown ScanSpec override"):
        ScanSpec.from_profile("balanced", nonsense=1)


def test_run_scan_table_names_the_profile(tmp_path: Path) -> None:
    result = run_scan(
        spec=ScanSpec.from_profile("balanced", lookback=48, min_bars=48),
        data_dir=_data(tmp_path),
        out_dir=tmp_path / "scan",
    )
    assert "profile: balanced" in result.table
    assert result.ranks[0].eligible is True


def test_scan_cli_profile_emits_spec_and_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _data(tmp_path)
    code = main(
        [
            "scan",
            "--data-dir",
            str(data),
            "--profile",
            "balanced",
            "--out",
            str(tmp_path / "scan"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spec"]["profile"] == "balanced"
    assert payload["spec"]["lookback"] == 168
    assert payload["spec"]["weights"] == WEIGHT_PRESETS["balanced"].to_dict()

    code = main(
        [
            "scan",
            "--data-dir",
            str(data),
            "--profile",
            "balanced",
            "--lookback",
            "48",
            "--min-bars",
            "48",
            "--out",
            str(tmp_path / "scan-override"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spec"]["profile"] == "balanced"
    assert payload["spec"]["lookback"] == 48
    assert payload["spec"]["min_bars"] == 48


def test_scan_cli_profile_and_preset_are_mutually_exclusive(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "scan",
                "--data-dir",
                str(tmp_path),
                "--profile",
                "balanced",
                "--preset",
                "news",
            ]
        )


def test_scan_cli_rejects_unknown_profile(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["scan", "--profile", "moon", "--data-dir", str(tmp_path)])


def test_profiles_cli_table_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profiles"]) == 0
    table = capsys.readouterr().out
    assert "profile" in table
    assert "trend_following" in table
    assert "mean_reversion" in table
    assert "weights" in table

    assert main(["profiles", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    by_name = {entry["name"]: entry for entry in payload}
    assert set(by_name) == set(SCAN_PROFILES)
    for name, profile in SCAN_PROFILES.items():
        assert by_name[name] == profile.to_dict()


@pytest.mark.parametrize("name", sorted(SCAN_PROFILES))
def test_every_profile_scans_a_full_universe_end_to_end(
    tmp_path: Path, full_universe: tuple[Path, str], name: str
) -> None:
    data, as_of = full_universe
    profile = SCAN_PROFILES[name]
    spec = ScanSpec.from_profile(name)
    out = tmp_path / f"scan-{name}"
    result = run_scan(spec=spec, data_dir=data, out_dir=out, as_of=as_of)
    assert result.errors == ()
    assert len(result.ranks) == 3
    assert all(rank.eligible for rank in result.ranks)
    assert result.spec.profile == name
    assert result.spec.weights == profile.weights
    for rank in result.ranks:
        components = rank.score.to_dict()
        for key in ("liquidity", "movement", "trend", "structure", "news", "quality"):
            assert 0.0 <= components[key] <= 1.0
        assert 0.0 <= rank.score.total <= 100.0
        if profile.windows > 1:
            assert rank.stability is not None
            assert rank.stability.windows == profile.windows
            assert rank.stability.std >= 0.0
        else:
            assert rank.stability is None
    assert f"profile: {name}" in result.table

    payload = json.loads((out / "scan.json").read_text())
    assert payload["spec"]["profile"] == name
    assert payload["spec"]["lookback"] == profile.lookback
    assert payload["spec"]["min_bars"] == profile.min_bars
    assert payload["spec"]["reference_bars"] == profile.reference_bars
    assert payload["spec"]["windows"] == profile.windows
    assert payload["spec"]["shortlist"] == profile.shortlist
    assert payload["spec"]["max_correlation"] == profile.max_correlation
    assert payload["spec"]["min_dollar_volume"] == profile.min_dollar_volume
    assert payload["universe"] == 3
    assert payload["scanned"] == 3
    assert payload["eligible"] == 3
    csv_text = (out / "ranking.csv").read_text()
    assert "AAA_USD" in csv_text
    assert "BBB_USD" in csv_text
    assert "CCC_USD" in csv_text

    selection = result.shortlist
    assert selection.limit == profile.shortlist
    assert selection.max_correlation == profile.max_correlation
    if profile.shortlist is not None:
        assert 1 <= len(selection.labels) <= profile.shortlist
        assert set(selection.labels) <= {"AAA_USD", "BBB_USD", "CCC_USD"}
    else:
        assert set(selection.labels) == {"AAA_USD", "BBB_USD", "CCC_USD"}
    if profile.max_correlation is not None:
        assert len(selection.excluded) >= 1


@pytest.mark.parametrize("name", sorted(SCAN_PROFILES))
def test_every_profile_enforces_its_liquidity_floor(
    tmp_path: Path, gate_universe: tuple[Path, str], name: str
) -> None:
    data, as_of = gate_universe
    profile = SCAN_PROFILES[name]
    result = run_scan(
        spec=ScanSpec.from_profile(name),
        data_dir=data,
        out_dir=tmp_path / f"liquidity-{name}",
        as_of=as_of,
    )
    by_label = {rank.label: rank for rank in result.ranks}
    assert by_label["HIGH_USD"].eligible
    if profile.min_dollar_volume is None:
        assert by_label["LOW_USD"].eligible
    else:
        assert not by_label["LOW_USD"].eligible
        assert any("below floor" in reason for reason in by_label["LOW_USD"].reasons)


@pytest.mark.parametrize("name", sorted(SCAN_PROFILES))
def test_every_profile_enforces_its_staleness_gate(
    tmp_path: Path, full_universe: tuple[Path, str], name: str
) -> None:
    data, last_bar = full_universe
    profile = SCAN_PROFILES[name]
    as_of = (pd.Timestamp(last_bar) + pd.Timedelta("30d")).isoformat()
    result = run_scan(
        spec=ScanSpec.from_profile(name),
        data_dir=data,
        out_dir=tmp_path / f"stale-{name}",
        as_of=as_of,
    )
    assert len(result.ranks) == 3
    for rank in result.ranks:
        if profile.max_stale is None:
            assert rank.eligible
        else:
            assert not rank.eligible
            assert any("max stale" in reason for reason in rank.reasons)


@pytest.mark.parametrize("name", sorted(SCAN_PROFILES))
def test_scan_cli_runs_every_profile(
    tmp_path: Path,
    full_universe: tuple[Path, str],
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    data, as_of = full_universe
    out = tmp_path / f"cli-{name}"
    code = main(
        [
            "scan",
            "--data-dir",
            str(data),
            "--profile",
            name,
            "--as-of",
            as_of,
            "--out",
            str(out),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spec"]["profile"] == name
    assert payload["spec"]["lookback"] == SCAN_PROFILES[name].lookback
    assert payload["scanned"] == 3
    assert payload["eligible"] == 3
    assert (out / "scan.json").is_file()
