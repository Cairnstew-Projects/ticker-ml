#!/usr/bin/env python3
"""Deterministic preflight for the scanner database, functionality, and action.

Emits a Markdown report for the daily data-quality action. The synthetic check
writes a temporary canonical dataset so it works in a clean CI checkout where
``data/`` is git-ignored, and the optional ``--suite-dir`` inspects the scanner
suite artifact produced by the sibling daily scanner job.

Run with ``PYTHONPATH=src`` (or ``nix develop``):

    python tools/check_scanner.py --data-dir data \
        --suite-dir /tmp/scanner-suite --out /tmp/preflight.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ticker_ml.data.frames import (
    PRICE_COLUMNS,
    SIGNAL_FIELDS,
    load_prices,
    load_signals,
    save_prices,
    sidecar_path,
    write_signals,
)
from ticker_ml.errors import DataContractError, TickerMLError
from ticker_ml.scanner import SCAN_PROFILES, ScanSpec, discover_tickers, run_profile_suite

ROOT = Path(__file__).resolve().parent.parent
SUITE_KEYS = {
    "created_at",
    "timeframe",
    "universe",
    "profile_count",
    "failed",
    "profiles",
}
SCAN_KEYS = {
    "created_at",
    "spec",
    "universe",
    "scanned",
    "eligible",
    "ranking",
    "shortlist",
    "errors",
}


def _synthetic_frame(bars: int, *, phase: float = 0.0, period: float = 17.0) -> pd.DataFrame:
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


def _synthetic_universe(root: Path, bars: int = 1100) -> tuple[Path, str]:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    for label, phase, period in (("AAA_USD", 0.0, 17.0), ("BBB_USD", 5.0, 9.0)):
        frame = _synthetic_frame(bars, phase=phase, period=period)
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
    return data, _synthetic_frame(bars).index[-1].isoformat()


def _check_profiles() -> tuple[list[str], bool]:
    names = tuple(SCAN_PROFILES)
    lines = [f"- profiles: {len(names)}", f"- names: {', '.join(names)}"]
    ok = True
    for name, profile in SCAN_PROFILES.items():
        total = sum(profile.weights.to_dict().values())
        if abs(total - 1.0) > 1e-6:
            lines.append(f"- FAIL {name}: weights sum to {total:.4f}, not 1.0")
            ok = False
            continue
        try:
            spec = ScanSpec.from_profile(name)
        except (TypeError, ValueError) as exc:
            lines.append(f"- FAIL {name}: spec does not resolve ({exc})")
            ok = False
            continue
        if spec.profile != name:
            lines.append(f"- FAIL {name}: spec reports profile {spec.profile!r}")
            ok = False
    lines.append(f"- every profile resolves a valid ScanSpec: {'ok' if ok else 'failed'}")
    return lines, ok


def _check_database(data_dir: Path, timeframe: str) -> tuple[list[str], bool]:
    lines: list[str] = []
    ok = True
    readme = data_dir / "README.md"
    if readme.is_file():
        text = readme.read_text()
        missing = [column for column in (*PRICE_COLUMNS, *SIGNAL_FIELDS) if column not in text]
        lines.append(f"- contract doc: {readme} present")
        if missing:
            lines.append(f"- FAIL contract doc missing canonical fields: {', '.join(missing)}")
            ok = False
        else:
            lines.append("- contract doc lists every canonical price and signal field: ok")
    else:
        lines.append(f"- FAIL contract doc missing: {readme}")
        ok = False

    try:
        inputs = discover_tickers(data_dir, timeframe)
    except (DataContractError, TickerMLError, ValueError) as exc:
        lines.append(f"- FAIL database discovery: {exc}")
        return lines, False
    if not inputs:
        lines.append(
            f"- canonical files: none for timeframe {timeframe!r} in {data_dir} "
            "(data/* is git-ignored; the scanner job fetches them daily)"
        )
        return lines, ok

    lines.append(f"- canonical files: {len(inputs)} ticker(s) for timeframe {timeframe!r}")
    signal_count = 0
    for item in inputs:
        try:
            prices = load_prices(item.prices)
        except (DataContractError, ValueError) as exc:
            lines.append(f"- FAIL {item.label}: prices unreadable ({exc})")
            ok = False
            continue
        missing_cells = {
            column: float(prices[column].isna().mean())
            for column in PRICE_COLUMNS
            if column in prices.columns
        }
        missing_text = ", ".join(
            f"{column}={share:.0%}" for column, share in missing_cells.items() if share > 0
        )
        detail = f"- {item.label}: {len(prices)} bars, {prices.index.min()} -> {prices.index.max()}"
        detail += f"; missing cells: {missing_text}" if missing_text else "; no missing cells"
        lines.append(detail)
        meta = sidecar_path(item.prices)
        if meta.is_file():
            try:
                metadata = json.loads(meta.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                lines.append(f"- FAIL {item.label}: metadata sidecar unreadable ({exc})")
                ok = False
            else:
                if not isinstance(metadata, dict):
                    lines.append(f"- FAIL {item.label}: metadata sidecar is not a JSON object")
                    ok = False
                else:
                    lines.append(
                        f"  - metadata: rows={metadata.get('rows')}, "
                        f"dropped={metadata.get('dropped_rows')}, "
                        f"missing={metadata.get('missing_cells')}, "
                        f"coverage={metadata.get('coverage')}"
                    )
        if item.signals is not None:
            signal_count += 1
            try:
                signals = load_signals(item.signals)
            except (DataContractError, ValueError) as exc:
                lines.append(f"- FAIL {item.label}: signals unreadable ({exc})")
                ok = False
                continue
            lines.append(f"  - signals: {len(signals)} vector(s), sparse by contract")
    if signal_count == 0:
        lines.append("- FAIL no signal files found for the canonical tickers; news coverage is 0")
        ok = False
    else:
        lines.append(f"- signal files: {signal_count}/{len(inputs)} ticker(s)")
    return lines, ok


def _validate_scan_payload(payload: dict[str, Any], *, label: str) -> list[str]:
    problems = [key for key in sorted(SCAN_KEYS) if key not in payload]
    if problems:
        return [f"{label}: scan payload missing {', '.join(problems)}"]
    return []


def _check_synthetic() -> tuple[list[str], bool]:
    lines: list[str] = []
    with tempfile.TemporaryDirectory(prefix="scanner-preflight-") as tmp:
        root = Path(tmp)
        data, as_of = _synthetic_universe(root)
        suite_dir = root / "suite"
        try:
            suite = run_profile_suite(
                data_dir=data,
                out_dir=suite_dir,
                as_of=as_of,
            )
        except (TickerMLError, ValueError) as exc:
            lines.append(f"- FAIL synthetic suite did not run: {exc}")
            return lines, False
        payload = json.loads((suite_dir / "suite.json").read_text())
        missing_suite = sorted(SUITE_KEYS - set(payload))
        if missing_suite:
            lines.append(f"- FAIL suite.json missing keys: {', '.join(missing_suite)}")
        lines.append(
            f"- synthetic universe: 2 tickers / 1100 bars; profiles run: {len(suite.profiles)}, "
            f"failed: {len(suite.failed)}"
        )
        lines.append(
            f"- suite.json keys present: {'ok' if not missing_suite else 'missing keys'}; "
            f"profile_count={payload.get('profile_count')}, failed={payload.get('failed')}"
        )
        ok = not missing_suite and not suite.failed and len(suite.profiles) == len(SCAN_PROFILES)
        for entry in suite.failed:
            lines.append(f"- FAIL profile {entry.profile}: {entry.error}")
        for entry in payload.get("profiles", []):
            name = entry.get("profile", "?")
            result = entry.get("scan")
            if not isinstance(result, dict):
                lines.append(f"- FAIL {name}: missing scan result in suite.json")
                ok = False
                continue
            problems = _validate_scan_payload(result, label=name)
            for problem in problems:
                lines.append(f"- FAIL {problem}")
                ok = False
            if not (suite_dir / name / "scan.json").is_file():
                lines.append(f"- FAIL {name}: scan.json was not written")
                ok = False
        if ok:
            lines.append("- all profiles completed and wrote scan.json plus suite.json: ok")
        return lines, ok


def _check_suite_artifact(suite_dir: Path | None) -> tuple[list[str], bool]:
    if suite_dir is None:
        lines = ["- latest scanner suite artifact: not available (not supplied)"]
        return lines, True
    if not suite_dir.is_dir():
        return [f"- FAIL suite artifact directory not found: {suite_dir}"], False
    suite_json = suite_dir / "suite.json"
    if not suite_json.is_file():
        return [f"- FAIL suite artifact missing {suite_json}"], False
    try:
        payload = json.loads(suite_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"- FAIL suite.json is not valid JSON: {exc}"], False
    if not isinstance(payload, dict):
        return [f"- FAIL suite.json is not a JSON object: {suite_json}"], False
    lines = [f"- artifact: {suite_dir}", f"- generated: {payload.get('created_at')}"]
    missing = sorted(SUITE_KEYS - set(payload))
    ok = not missing
    if missing:
        lines.append(f"- FAIL suite.json missing keys: {', '.join(missing)}")
    universe = payload.get("universe", [])
    if isinstance(universe, list):
        universe_text = ", ".join(str(item) for item in universe)
    else:
        lines.append("- FAIL suite.json 'universe' is not a list")
        ok = False
        universe_text = "(invalid)"
    lines.append(
        f"- profiles: {payload.get('profile_count')}, failed: {payload.get('failed')}, "
        f"universe: {universe_text or '(none)'}, "
        f"timeframe: {payload.get('timeframe')}"
    )
    profiles = payload.get("profiles", [])
    if not isinstance(profiles, list):
        lines.append("- FAIL suite.json 'profiles' is not a list")
        return lines, False
    saw_rank = False
    saw_signals = False
    for position, entry in enumerate(profiles, start=1):
        if not isinstance(entry, dict):
            lines.append(f"- FAIL profile entry {position} is not a JSON object")
            ok = False
            continue
        name = entry.get("profile")
        if not isinstance(name, str) or not name:
            lines.append(f"- FAIL profile entry {position} has no valid profile name")
            ok = False
            continue
        if entry.get("error"):
            lines.append(f"- FAIL {name}: {entry['error']}")
            ok = False
            continue
        scan = entry.get("scan")
        if not isinstance(scan, dict):
            lines.append(f"- FAIL {name}: missing scan payload")
            ok = False
            continue
        scan_problems = _validate_scan_payload(scan, label=name)
        for problem in scan_problems:
            lines.append(f"- FAIL {problem}")
            ok = False
        if not (suite_dir / name / "scan.json").is_file():
            lines.append(f"- FAIL {name}: scan.json missing from artifact")
            ok = False
        ranking = scan.get("ranking")
        if not isinstance(ranking, list):
            lines.append(f"- FAIL {name}: scan ranking is not a list")
            ok = False
            ranking = []
        if ranking:
            saw_rank = True
            signal_count = sum(
                1 for rank in ranking if isinstance(rank, dict) and rank.get("signals") is not None
            )
            if signal_count:
                saw_signals = True
        else:
            signal_count = 0
        top = ranking[0] if ranking else None
        top_text = "-"
        if isinstance(top, dict):
            top_score = top.get("score")
            total = top_score.get("total") if isinstance(top_score, dict) else None
            total_text = "-"
            if isinstance(total, (int, float)) and not isinstance(total, bool):
                try:
                    total_value = float(total)
                except (OverflowError, ValueError):
                    lines.append(f"- FAIL {name}: scan top score is not a finite number")
                    ok = False
                else:
                    if math.isfinite(total_value):
                        total_text = f"{total_value:.1f}"
                    else:
                        lines.append(f"- FAIL {name}: scan top score is not a finite number")
                        ok = False
            else:
                lines.append(f"- FAIL {name}: scan top score is not numeric")
                ok = False
            top_text = f"{top.get('label')} {total_text}"
        errors = scan.get("errors")
        if not isinstance(errors, list):
            lines.append(f"- FAIL {name}: scan errors is not a list")
            ok = False
            errors = []
        error_count = len(errors)
        lines.append(
            f"- {name}: scanned={entry.get('scanned')}, eligible={entry.get('eligible')}, "
            f"top={top_text}, signals={signal_count}/{len(ranking)}, "
            f"errors={error_count}"
        )
        skipped = [
            rank.get("label")
            for rank in ranking
            if isinstance(rank, dict) and not rank.get("eligible")
        ]
        if skipped and len(skipped) == len(ranking):
            reasons = sorted(
                {
                    reason.split("(")[0].strip()
                    for rank in ranking
                    if isinstance(rank, dict)
                    for reason in (
                        rank.get("reasons") if isinstance(rank.get("reasons"), list) else []
                    )
                    if isinstance(reason, str)
                }
            )
            lines.append(
                f"  - all scanned tickers were ineligible ({', '.join(skipped)}): "
                f"{'; '.join(reasons[:3]) or 'see scan.json'}"
            )
    if saw_rank and not saw_signals:
        lines.append(
            "- FAIL no scanned ticker has a signals file; news scores use zero observed signal"
        )
        ok = False
    if ok:
        lines.append("- suite artifact schema and per-profile files: ok")
    return lines, ok


def _check_action() -> tuple[list[str], bool]:
    lines: list[str] = []
    ok = True
    prompt = ROOT / "prompts" / "data-quality.md"
    if not prompt.is_file():
        lines.append(f"- FAIL prompt missing: {prompt}")
        ok = False
    else:
        text = prompt.read_text()
        required = [
            "name: data-quality",
            "agent: build",
            "## Task",
            "## Constraints",
            "## Output",
            "FINDINGS:",
            "upstream.json",
            "Cairnstew-Projects/tickerkit",
            "Cairnstew-Projects/ticker-news-signals",
        ]
        missing = [needle for needle in required if needle not in text]
        if missing:
            lines.append(f"- FAIL prompt missing required text: {', '.join(missing)}")
            ok = False
        else:
            lines.append(
                f"- prompt: {prompt.relative_to(ROOT)} has task/constraints/output/upstream contract: ok"
            )

    config_path = ROOT / ".opencode-ci.json"
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        lines.append(f"- FAIL .opencode-ci.json unreadable: {exc}")
        ok = False
        config = {}
    upstream = config.get("upstream", {}) if isinstance(config, dict) else {}
    upstream_ok = (
        upstream.get("enabled") is True
        and upstream.get("mode") in {"propose", "file"}
        and "Cairnstew-Projects" in (upstream.get("owners") or [])
    )
    if upstream_ok:
        lines.append(
            f"- upstream config: enabled, mode={upstream.get('mode')}, "
            f"owners={upstream.get('owners')}: ok"
        )
    else:
        lines.append("- FAIL upstream config must be enabled with Cairnstew-Projects allowed")
        ok = False

    workflow = ROOT / ".github" / "workflows" / "opencode-scheduled.yml"
    if not workflow.is_file():
        lines.append(f"- FAIL workflow missing: {workflow}")
        ok = False
    else:
        text = workflow.read_text()
        required = [
            "data-quality:",
            "prompt-template: data-quality",
            "upstream.json",
            "scanner-suite:",
        ]
        missing = [needle for needle in required if needle not in text]
        if missing:
            lines.append(f"- FAIL workflow missing required text: {', '.join(missing)}")
            ok = False
        else:
            lines.append(
                "- daily workflow: data-quality job, local prompt, upstream filing, and scanner-suite job are wired: ok"
            )
    lines.append(f"- action self-check: {'ok' if ok else 'issues found'}")
    return lines, ok


def _section(title: str, lines: list[str]) -> list[str]:
    return [f"## {title}", "", *lines, ""]


def build_report(data_dir: Path, timeframe: str, suite_dir: Path | None) -> tuple[str, bool]:
    sections: list[str] = []
    checks: list[bool] = []
    for title, (lines, ok) in (
        ("Profile registry", _check_profiles()),
        (f"Scanner database (`{data_dir}`)", _check_database(data_dir, timeframe)),
        ("Scanner functionality (offline synthetic suite)", _check_synthetic()),
        ("Latest scanner suite artifact", _check_suite_artifact(suite_dir)),
        ("Data-quality action self-check", _check_action()),
    ):
        sections.extend(_section(title, lines))
        checks.append(ok)
    overall = all(checks)
    header = [
        "# Scanner and action preflight",
        "",
        f"Generated: {pd.Timestamp.now(tz='UTC').isoformat()}",
        f"Timeframe: {timeframe}",
        f"OVERALL: {'PASS' if overall else 'FAIL'}",
        "",
    ]
    return "\n".join(header + sections).rstrip() + "\n", overall


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=None,
        help="scanner-suite artifact directory (suite.json plus per-profile dirs)",
    )
    parser.add_argument("--out", type=Path, default=None, help="write the report here")
    args = parser.parse_args()
    report, overall = build_report(args.data_dir, args.timeframe, args.suite_dir)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
        print(f"wrote {args.out} (OVERALL: {'PASS' if overall else 'FAIL'})")
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
