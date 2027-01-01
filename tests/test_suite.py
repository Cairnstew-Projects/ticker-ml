"""Daily scanner-suite runner: dynamic profiles, JSON output, and failure isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ticker_ml.scanner.suite as scanner_suite
from ticker_ml.cli import main
from ticker_ml.config import Config
from ticker_ml.data.frames import save_prices, sidecar_path
from ticker_ml.scanner import (
    SCAN_PROFILES,
    WEIGHT_PRESETS,
    ScanProfile,
    ScanResult,
    ScanSpec,
    TickerInput,
    run_profile_suite,
)


def _frame(bars: int, *, phase: float = 0.0, period: float = 17.0) -> pd.DataFrame:
    index = pd.date_range("2026-01-01T00:00:00Z", periods=bars, freq="1h", tz="UTC")
    steps = 0.0002 + 0.01 * np.sin((np.arange(bars, dtype=np.float64) + phase) / period)
    close = 100.0 * np.exp(np.cumsum(steps))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 5_000_000.0,
        },
        index=index,
    )


def _universe(tmp_path: Path, bars: int = 1100) -> tuple[Path, str]:
    data = tmp_path / "data"
    data.mkdir()
    for label, phase, period in (("AAA_USD", 0.0, 17.0), ("BBB_USD", 5.0, 9.0)):
        frame = _frame(bars, phase=phase, period=period)
        save_prices(frame, data / f"{label}_1h_prices.csv")
    return data, _frame(bars).index[-1].isoformat()


def test_suite_runs_every_registered_profile_and_writes_json(tmp_path: Path) -> None:
    data, as_of = _universe(tmp_path)
    out = tmp_path / "suite"
    suite = run_profile_suite(data_dir=data, out_dir=out, as_of=as_of)

    assert tuple(entry.profile for entry in suite.profiles) == tuple(SCAN_PROFILES)
    assert suite.failed == ()
    assert suite.universe == ("AAA_USD", "BBB_USD")

    payload = json.loads((out / "suite.json").read_text())
    assert payload["profile_count"] == len(SCAN_PROFILES)
    assert payload["failed"] == 0
    assert payload["universe"] == ["AAA_USD", "BBB_USD"]
    assert payload["timeframe"] == "1h"
    assert payload["as_of"] == as_of
    assert [entry["profile"] for entry in payload["profiles"]] == list(SCAN_PROFILES)

    for entry in payload["profiles"]:
        name = entry["profile"]
        assert (out / name / "scan.json").is_file()
        assert Path(entry["scan_json"]) == out / name / "scan.json"
        if name == "news":
            assert entry["eligible"] == 0
            assert "news coverage" in " ".join(entry["ineligible"]["AAA_USD"])
        else:
            assert entry["eligible"] >= 1
        assert entry["scan"]["spec"]["profile"] == name
        assert entry["scan"]["scanned"] == 2


def test_suite_includes_a_profile_added_to_the_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    probe = ScanProfile(
        name="probe",
        strategy="probe",
        description="profile added after the runner was written",
        weights=WEIGHT_PRESETS["balanced"],
        lookback=24,
        min_bars=24,
        reference_bars=48,
        windows=2,
    )
    monkeypatch.setitem(SCAN_PROFILES, "probe", probe)
    out = tmp_path / "suite"
    suite = run_profile_suite(data_dir=data, out_dir=out, as_of=as_of)

    assert "probe" in [entry.profile for entry in suite.profiles]
    assert (out / "probe" / "scan.json").is_file()
    payload = json.loads((out / "suite.json").read_text())
    assert "probe" in [entry["profile"] for entry in payload["profiles"]]
    probe_entry = next(entry for entry in payload["profiles"] if entry["profile"] == "probe")
    assert probe_entry["scan"]["spec"]["windows"] == 2


def test_suite_rejects_an_empty_profile_list(tmp_path: Path) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    with pytest.raises(ValueError, match="at least one scan profile"):
        run_profile_suite(
            data_dir=data,
            out_dir=tmp_path / "suite",
            profiles=[],
            as_of=as_of,
        )


def test_suite_records_a_failed_profile_and_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    original = scanner_suite.run_scan

    def flaky(
        inputs: tuple[TickerInput, ...] | None = None,
        *,
        spec: ScanSpec | None = None,
        data_dir: str | Path | None = None,
        out_dir: str | Path | None = None,
        as_of: pd.Timestamp | str | None = None,
        config: Config | None = None,
    ) -> ScanResult:
        if spec is not None and spec.profile == "liquid":
            raise ValueError("boom")
        return original(
            inputs,
            spec=spec,
            data_dir=data_dir,
            out_dir=out_dir,
            as_of=as_of,
            config=config,
        )

    monkeypatch.setattr(scanner_suite, "run_scan", flaky)
    out = tmp_path / "suite"
    suite = run_profile_suite(
        data_dir=data, out_dir=out, as_of=as_of, profiles=["balanced", "liquid"]
    )

    assert [entry.profile for entry in suite.failed] == ["liquid"]
    assert suite.profiles[0].result is not None
    payload = json.loads((out / "suite.json").read_text())
    assert payload["failed"] == 1
    failed = payload["profiles"][1]
    assert failed["profile"] == "liquid"
    assert failed["error"] == "boom"
    assert "scan" not in failed
    assert (out / "balanced" / "scan.json").is_file()


def test_scan_suite_cli_json_subset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    out = tmp_path / "cli-suite"
    code = main(
        [
            "scan-suite",
            "--data-dir",
            str(data),
            "--profiles",
            "balanced,liquid",
            "--as-of",
            as_of,
            "--out",
            str(out),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert [entry["profile"] for entry in payload["profiles"]] == ["balanced", "liquid"]
    assert payload["profile_count"] == 2
    assert (out / "suite.json").is_file()
    assert (out / "balanced" / "scan.json").is_file()


def test_scan_suite_cli_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    out = tmp_path / "cli-table"
    code = main(
        [
            "scan-suite",
            "--data-dir",
            str(data),
            "--profiles",
            "balanced",
            "--as-of",
            as_of,
            "--out",
            str(out),
        ]
    )
    assert code == 0
    table = capsys.readouterr().out
    assert "balanced" in table
    assert "profiles: 1" in table
    assert "not a forecast" in table


def test_scan_suite_cli_rejects_unknown_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, _ = _universe(tmp_path, bars=240)
    code = main(
        [
            "scan-suite",
            "--data-dir",
            str(data),
            "--profiles",
            "moon",
            "--out",
            str(tmp_path / "bad"),
        ]
    )
    assert code == 1
    assert "unknown scan profile" in capsys.readouterr().err


def test_suite_exposes_ineligible_skip_reasons(tmp_path: Path) -> None:
    from ticker_ml.scanner.render import suite_table

    data = tmp_path / "data"
    data.mkdir()
    save_prices(_frame(240), data / "AAA_USD_1h_prices.csv")
    save_prices(_frame(50), data / "BBB_USD_1h_prices.csv")
    out = tmp_path / "suite"
    suite = run_profile_suite(
        data_dir=data,
        out_dir=out,
        profiles=["balanced"],
        as_of=_frame(240).index[-1].isoformat(),
    )
    payload = json.loads((out / "suite.json").read_text())
    entry = payload["profiles"][0]
    assert entry["eligible"] == 1
    assert "BBB_USD" in entry["ineligible"]
    assert "only 50 bars" in " ".join(entry["ineligible"]["BBB_USD"])
    table = suite_table(suite)
    assert "skip BBB_USD" in table
    assert "only 50 bars" in table


def test_suite_json_omits_non_finite_numbers(tmp_path: Path) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    out = tmp_path / "suite"
    run_profile_suite(data_dir=data, out_dir=out, profiles=["balanced"], as_of=as_of)

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    json.loads((out / "suite.json").read_text(), parse_constant=reject_constant)
    json.loads((out / "balanced" / "scan.json").read_text(), parse_constant=reject_constant)


def test_suite_embeds_sidecar_provenance_with_nulls_when_absent(tmp_path: Path) -> None:
    data, as_of = _universe(tmp_path, bars=240)
    sidecar_path(data / "AAA_USD_1h_prices.csv").write_text(
        json.dumps(
            {
                "ticker": "AAA_USD",
                "timeframe": "1h",
                "command": ["tickerkit", "AAA_USD", "--history", "--json"],
                "rows": 240,
                "dropped_rows": 0,
                "missing_cells": {"volume": 0.0},
                "candle_source": "consensus",
                "coverage": {"fields": {"close": 1.0}},
            }
        )
    )
    out = tmp_path / "suite"
    run_profile_suite(data_dir=data, out_dir=out, profiles=["balanced"], as_of=as_of)
    payload = json.loads((out / "suite.json").read_text())
    assert payload["prices_meta"]["AAA_USD"]["rows"] == 240
    assert payload["prices_meta"]["AAA_USD"]["candle_source"] == "consensus"
    assert payload["prices_meta"]["BBB_USD"] is None
    assert payload["signals_meta"]["AAA_USD"] is None
    assert payload["signals_meta"]["BBB_USD"] is None
    embedded = {
        rank["label"]: rank["prices_meta"] for rank in payload["profiles"][0]["scan"]["ranking"]
    }
    assert embedded["AAA_USD"]["rows"] == 240
    assert embedded["BBB_USD"] is None


def test_suite_exposes_signal_coverage_per_ticker(tmp_path: Path) -> None:
    from ticker_ml.sources import write_signals

    data, as_of = _universe(tmp_path, bars=240)
    frame = _frame(240)
    records = [
        {
            "ticker": "AAA_USD",
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "sentiment_score": 0.2,
            "article_count": 1,
            "novelty_flag": False,
        }
        for stamp in frame.index
    ]
    write_signals(records, data / "AAA_USD_signals.jsonl")
    out = tmp_path / "suite"
    run_profile_suite(data_dir=data, out_dir=out, as_of=as_of, profiles=["balanced"])
    payload = json.loads((out / "suite.json").read_text())
    assert payload["signals_present"] == {"AAA_USD": True, "BBB_USD": False}
    assert set(payload["news_coverage"]) == {"AAA_USD", "BBB_USD"}
    assert payload["news_coverage"]["AAA_USD"] == pytest.approx(1.0)
    assert payload["news_coverage"]["BBB_USD"] == pytest.approx(0.0)
    entry = payload["profiles"][0]
    assert entry["signals_present"] == {"AAA_USD": True, "BBB_USD": False}
    assert set(entry["news_coverage"]) == {"AAA_USD", "BBB_USD"}
