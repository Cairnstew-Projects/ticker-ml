"""Preflight script: the data-quality action's scanner and action self-check."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "check_scanner.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_check_scanner_fails_when_no_suite_artifact_is_supplied(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert "OVERALL: FAIL" in text
    assert "FAIL latest scanner suite artifact missing" in text
    assert "profiles: 14" in text
    assert "canonical files: none" in text
    assert "all profiles completed" in text
    assert "action self-check: ok" in text


def test_check_scanner_reports_a_missing_contract_and_data_dir(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert "FAIL contract doc missing" in text
    assert "OVERALL: FAIL" in text


def test_check_scanner_synthetic_suite_works_for_another_timeframe(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--timeframe", "4h", "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert "all profiles completed" in text
    assert "canonical files: none for timeframe '4h'" in text
    assert "FAIL latest scanner suite artifact missing" in text


def test_check_scanner_fails_when_the_supplied_suite_artifact_is_missing(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    report = tmp_path / "preflight.md"
    missing = tmp_path / "missing-suite"
    result = _run("--data-dir", str(data), "--suite-dir", str(missing), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert f"FAIL suite artifact directory not found: {missing}" in text


def test_check_scanner_flags_a_suite_artifact_with_no_signals(tmp_path: Path) -> None:
    import pandas as pd

    from ticker_ml.data.frames import save_prices
    from ticker_ml.scanner import run_profile_suite

    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    source = tmp_path / "source"
    source.mkdir()
    index = pd.date_range("2026-01-01", periods=240, freq="h", tz="UTC", name="timestamp")
    close = pd.Series(range(240), index=index, dtype="float64") + 100.0
    save_prices(
        pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
            index=index,
        ),
        source / "AAA_USD_1h_prices.csv",
    )
    suite_dir = tmp_path / "suite"
    run_profile_suite(
        data_dir=source,
        out_dir=suite_dir,
        profiles=["balanced"],
        as_of=index[-1].isoformat(),
    )
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--suite-dir", str(suite_dir), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert "no scanned ticker has a signals file" in text
    assert "signals=0/" in text


def test_check_scanner_reports_partial_ineligible_reasons(tmp_path: Path) -> None:
    import pandas as pd

    from ticker_ml.data.frames import save_prices
    from ticker_ml.scanner import run_profile_suite

    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    source = tmp_path / "source"
    source.mkdir()
    index = pd.date_range("2026-01-01", periods=240, freq="h", tz="UTC", name="timestamp")
    close = pd.Series(range(240), index=index, dtype="float64") + 100.0
    for label, rows in (("AAA_USD", 240), ("BBB_USD", 50)):
        use = index[:rows]
        price = close.iloc[:rows]
        save_prices(
            pd.DataFrame(
                {"open": price, "high": price, "low": price, "close": price, "volume": 1.0},
                index=use,
            ),
            source / f"{label}_1h_prices.csv",
        )
    signals = [
        {
            "ticker": "AAA_USD",
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "sentiment_score": 0.2,
            "article_count": 1,
            "novelty_flag": False,
        }
        for stamp in index
    ]
    from ticker_ml.data.frames import write_signals

    write_signals(signals, source / "AAA_USD_signals.jsonl")
    suite_dir = tmp_path / "suite"
    run_profile_suite(
        data_dir=source,
        out_dir=suite_dir,
        profiles=["balanced"],
        as_of=index[-1].isoformat(),
    )
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--suite-dir", str(suite_dir), "--out", str(report))
    assert result.returncode == 0
    text = report.read_text()
    assert "BBB_USD" in text
    assert "only 50 bars (need 200)" in text


def test_check_scanner_rejects_non_object_suite_artifact(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    (suite_dir / "suite.json").write_text("[]\n")
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--suite-dir", str(suite_dir), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert "suite.json is not a JSON object" in text


def test_check_scanner_rejects_malformed_suite_fields(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    suite_dir = tmp_path / "suite"
    (suite_dir / "balanced").mkdir(parents=True)
    (suite_dir / "balanced" / "scan.json").write_text("{}\n")
    scan = {
        "created_at": "2026-01-01T00:00:00+00:00",
        "spec": {},
        "universe": 1,
        "scanned": 1,
        "eligible": 1,
        "ranking": [
            {
                "label": "AAA_USD",
                "eligible": True,
                "signals": "signals.jsonl",
                "score": {"total": 10**400},
                "reasons": [],
            }
        ],
        "shortlist": {},
        "errors": "bad",
    }
    suite = {
        "created_at": "2026-01-01T00:00:00+00:00",
        "timeframe": "1h",
        "universe": "AAA_USD",
        "profile_count": 1,
        "failed": 0,
        "profiles": [
            {"profile": "balanced", "scanned": 1, "eligible": 1, "scan": scan},
        ],
    }
    (suite_dir / "suite.json").write_text(json.dumps(suite))
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--suite-dir", str(suite_dir), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: FAIL" in result.stdout
    text = report.read_text()
    assert "suite.json 'universe' is not a list" in text
    assert "balanced: scan errors is not a list" in text
    assert "balanced: scan top score is not a finite number" in text
