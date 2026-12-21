"""Preflight script: the data-quality action's scanner and action self-check."""

from __future__ import annotations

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


def test_check_scanner_passes_on_clean_checkout_with_contract_doc(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "README.md", data / "README.md")
    report = tmp_path / "preflight.md"
    result = _run("--data-dir", str(data), "--out", str(report))
    assert result.returncode == 0
    assert "OVERALL: PASS" in result.stdout
    text = report.read_text()
    assert "OVERALL: PASS" in text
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
