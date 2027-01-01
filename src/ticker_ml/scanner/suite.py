"""Run every registered scanner profile over one universe and store JSON results.

The profile list is read from :data:`SCAN_PROFILES` at call time, so a new
profile added in ``profiles.py`` is included automatically. Each profile writes
its own ``scan.json`` / ``ranking.csv`` under a subdirectory of the suite and
the suite writes one self-contained ``suite.json`` next to them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import Config, utc_stamp
from ..errors import TickerMLError
from ..serialization import dumps_strict, finite_or_none
from .profiles import SCAN_PROFILES, profile_for
from .scan import ScanResult, ScanSpec, TickerInput, discover_tickers, run_scan


@dataclass(frozen=True, slots=True)
class ProfileSuiteEntry:
    """One profile's run inside the suite, or the error that stopped it."""

    profile: str
    strategy: str
    description: str
    run_dir: Path
    result: ScanResult | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "profile": self.profile,
            "strategy": self.strategy,
            "description": self.description,
            "run_dir": str(self.run_dir),
        }
        if self.result is None:
            payload["error"] = self.error or "scan failed"
            return payload
        payload.update(
            {
                "universe": len(self.result.ranks) + len(self.result.errors),
                "scanned": len(self.result.ranks),
                "eligible": len(self.result.eligible),
                "signals_present": {
                    rank.label: rank.signals is not None for rank in self.result.ranks
                },
                "news_coverage": {
                    rank.label: finite_or_none(rank.features.news_coverage)
                    for rank in self.result.ranks
                },
                "ineligible": {
                    rank.label: list(rank.reasons)
                    for rank in self.result.ranks
                    if not rank.eligible
                },
                "shortlist": list(self.result.shortlist.labels),
                "scan_json": str(self.run_dir / "scan.json"),
                "scan": self.result.to_dict(),
            }
        )
        return payload


@dataclass(frozen=True, slots=True)
class ScannerSuiteResult:
    """All profile runs for one universe, with the suite directory on disk."""

    created_at: str
    out_dir: Path
    timeframe: str
    universe: tuple[str, ...]
    profiles: tuple[ProfileSuiteEntry, ...]
    as_of: str | None = None
    signals_present: dict[str, bool] = field(default_factory=dict)
    news_coverage: dict[str, float] = field(default_factory=dict)
    prices_meta: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    signals_meta: dict[str, dict[str, Any] | None] = field(default_factory=dict)

    @property
    def failed(self) -> tuple[ProfileSuiteEntry, ...]:
        return tuple(entry for entry in self.profiles if entry.error is not None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "as_of": self.as_of,
            "timeframe": self.timeframe,
            "universe": list(self.universe),
            "signals_present": dict(self.signals_present),
            "news_coverage": {
                label: finite_or_none(value) for label, value in self.news_coverage.items()
            },
            "prices_meta": dict(self.prices_meta),
            "signals_meta": dict(self.signals_meta),
            "profile_count": len(self.profiles),
            "failed": len(self.failed),
            "out_dir": str(self.out_dir),
            "profiles": [entry.to_dict() for entry in self.profiles],
        }


def _profile_names(profiles: Sequence[str] | None) -> tuple[str, ...]:
    if profiles is None:
        return tuple(SCAN_PROFILES)
    names = tuple(dict.fromkeys(name.strip() for name in profiles if name.strip()))
    if not names:
        raise ValueError("at least one scan profile is required")
    for name in names:
        profile_for(name)
    return names


def run_profile_suite(
    inputs: tuple[TickerInput, ...] | None = None,
    *,
    profiles: Sequence[str] | None = None,
    timeframe: str = "1h",
    frequency: str | None = None,
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    as_of: pd.Timestamp | str | None = None,
    config: Config | None = None,
) -> ScannerSuiteResult:
    """Run every selected profile and write ``<out_dir>/<profile>/scan.json``.

    ``profiles=None`` uses every entry currently in :data:`SCAN_PROFILES`.
    A profile that fails is recorded in the result instead of aborting the
    others; the suite still writes ``suite.json`` with the partial result.
    """
    config = config or Config.from_env()
    folder = Path(data_dir) if data_dir is not None else config.data_dir
    items = inputs if inputs is not None else discover_tickers(folder, timeframe)
    if not items:
        raise TickerMLError(
            f"no canonical prices files found in {folder} for timeframe {timeframe!r}; "
            "run `ticker-ml fetch` first or pass tickers explicitly"
        )
    names = _profile_names(profiles)
    suite_dir = (
        Path(out_dir) if out_dir is not None else config.runs_dir / "scans" / f"suite-{utc_stamp()}"
    )
    suite_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).isoformat()

    entries: list[ProfileSuiteEntry] = []
    for name in names:
        profile = profile_for(name)
        profile_dir = suite_dir / name
        try:
            spec = ScanSpec.from_profile(name, timeframe=timeframe, frequency=frequency)
            result = run_scan(
                items,
                spec=spec,
                out_dir=profile_dir,
                as_of=as_of,
                config=config,
            )
        except (TickerMLError, ValueError) as exc:
            entries.append(
                ProfileSuiteEntry(
                    profile=name,
                    strategy=profile.strategy,
                    description=profile.description,
                    run_dir=profile_dir,
                    error=str(exc),
                )
            )
            continue
        entries.append(
            ProfileSuiteEntry(
                profile=name,
                strategy=profile.strategy,
                description=profile.description,
                run_dir=profile_dir,
                result=result,
            )
        )

    coverage: dict[str, float] = {}
    prices_meta: dict[str, dict[str, Any] | None] = {}
    signals_meta: dict[str, dict[str, Any] | None] = {}
    for entry in entries:
        if entry.result is None:
            continue
        for rank in entry.result.ranks:
            coverage.setdefault(rank.label, rank.features.news_coverage)
            prices_meta.setdefault(rank.label, rank.prices_meta)
            signals_meta.setdefault(rank.label, rank.signals_meta)
    suite = ScannerSuiteResult(
        created_at=created_at,
        out_dir=suite_dir,
        timeframe=timeframe,
        universe=tuple(item.label for item in items),
        profiles=tuple(entries),
        as_of=str(as_of) if as_of is not None else None,
        signals_present={item.label: item.signals is not None for item in items},
        news_coverage=coverage,
        prices_meta=prices_meta,
        signals_meta=signals_meta,
    )
    (suite_dir / "suite.json").write_text(dumps_strict(suite.to_dict()) + "\n")
    return suite


__all__ = ["ProfileSuiteEntry", "ScannerSuiteResult", "run_profile_suite"]
