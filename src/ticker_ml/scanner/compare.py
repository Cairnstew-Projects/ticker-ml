"""Compare two saved scan runs: rank movement, entrants, and exits.

A scan is a point-in-time triage snapshot. Walking it across folds (see
``docs/rl-roadmap.md``) only helps if the shortlist changes are visible: which
tickers entered or left the ranking, how far they moved, and whether an
eligibility gate flipped. This module reads two ``scan.json`` files and never
recomputes scores.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import TickerMLError


@dataclass(frozen=True, slots=True)
class RankSnapshot:
    """One ticker's place in a saved scan."""

    label: str
    rank: int
    eligible: bool
    score: float
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "rank": self.rank,
            "eligible": self.eligible,
            "score": self.score,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class ScanSnapshot:
    """The comparable facts from one ``scan.json`` payload."""

    run_dir: Path
    created_at: str | None
    ranking: dict[str, RankSnapshot]

    @classmethod
    def from_dir(cls, run_dir: str | Path) -> ScanSnapshot:
        folder = Path(run_dir)
        path = folder / "scan.json" if folder.is_dir() else folder
        if not path.is_file():
            raise TickerMLError(f"scan file not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TickerMLError(f"{path}: invalid JSON ({exc})") from exc
        if not isinstance(payload, dict):
            raise TickerMLError(f"{path}: expected a JSON object")
        rows = payload.get("ranking")
        if not isinstance(rows, list):
            raise TickerMLError(f"{path}: missing 'ranking' list")
        ranking: dict[str, RankSnapshot] = {}
        for position, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise TickerMLError(f"{path}: ranking row {position} has no label")
            label = row.get("label")
            if not isinstance(label, str) or not label.strip():
                raise TickerMLError(f"{path}: ranking row {position} has no label")
            score = row.get("score")
            if not isinstance(score, dict):
                raise TickerMLError(f"{path}: ranking row {position} score is not an object")
            if "total" not in score:
                raise TickerMLError(f"{path}: ranking row {position} has no numeric score")
            try:
                total = float(score["total"])
            except (TypeError, ValueError, OverflowError) as exc:
                raise TickerMLError(
                    f"{path}: ranking row {position} has a non-numeric score"
                ) from exc
            if not math.isfinite(total):
                raise TickerMLError(f"{path}: ranking row {position} has a non-finite score")
            eligible = row.get("eligible", False)
            if not isinstance(eligible, bool):
                raise TickerMLError(f"{path}: ranking row {position} eligible is not a boolean")
            reasons = row.get("reasons", [])
            if reasons is None:
                reasons = ()
            if not isinstance(reasons, (list, tuple)):
                raise TickerMLError(f"{path}: ranking row {position} reasons is not a list")
            if not all(isinstance(reason, str) for reason in reasons):
                raise TickerMLError(f"{path}: ranking row {position} reasons must be strings")
            if label in ranking:
                raise TickerMLError(f"{path}: duplicate ranking label {label!r}")
            ranking[label] = RankSnapshot(
                label=label,
                rank=position,
                eligible=eligible,
                score=total,
                reasons=tuple(reasons),
            )
        return cls(
            run_dir=folder,
            created_at=payload.get("created_at")
            if isinstance(payload.get("created_at"), str)
            else None,
            ranking=ranking,
        )


@dataclass(frozen=True, slots=True)
class RankChange:
    """How one label moved between the two scans."""

    label: str
    before: RankSnapshot | None
    after: RankSnapshot | None
    rank_delta: int | None
    score_delta: float | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "before": self.before.to_dict() if self.before is not None else None,
            "after": self.after.to_dict() if self.after is not None else None,
            "rank_delta": self.rank_delta,
            "score_delta": self.score_delta,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class ScanComparison:
    """The diff between a ``before`` and ``after`` scan run."""

    before: ScanSnapshot
    after: ScanSnapshot
    changes: tuple[RankChange, ...]
    table: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": {
                "run_dir": str(self.before.run_dir),
                "created_at": self.before.created_at,
            },
            "after": {
                "run_dir": str(self.after.run_dir),
                "created_at": self.after.created_at,
            },
            "changes": [change.to_dict() for change in self.changes],
        }


def _status(before: RankSnapshot | None, after: RankSnapshot | None, rank_delta: int | None) -> str:
    if before is None and after is not None:
        return "new"
    if after is None and before is not None:
        return "gone"
    assert before is not None and after is not None
    if before.eligible != after.eligible:
        return "eligible" if after.eligible else "ineligible"
    if rank_delta is None or rank_delta == 0:
        return "same"
    return "up" if rank_delta > 0 else "down"


def comparison_table(
    before: ScanSnapshot, after: ScanSnapshot, changes: tuple[RankChange, ...]
) -> str:
    lines = [
        f"scan diff: {before.run_dir} -> {after.run_dir}",
        "",
        f"{'ticker':<16} {'before':>6} {'after':>6} {'d-rank':>6} {'d-score':>7}  status",
        "-" * 64,
    ]
    for change in changes:
        before_rank = str(change.before.rank) if change.before is not None else "-"
        after_rank = str(change.after.rank) if change.after is not None else "-"
        delta_rank = f"{change.rank_delta:+d}" if change.rank_delta is not None else "-"
        delta_score = f"{change.score_delta:+.1f}" if change.score_delta is not None else "-"
        lines.append(
            f"{change.label:<16} {before_rank:>6} {after_rank:>6} "
            f"{delta_rank:>6} {delta_score:>7}  {change.status}"
        )
    if not changes:
        lines.append("  (no tickers in either scan)")
    lines.append("")
    lines.append("d-rank > 0 means the ticker moved up; d-score is after - before.")
    return "\n".join(lines)


def compare_scans(before_dir: str | Path, after_dir: str | Path) -> ScanComparison:
    """Diff two saved scan runs by label, preserving label order from both."""
    before = ScanSnapshot.from_dir(before_dir)
    after = ScanSnapshot.from_dir(after_dir)
    labels: list[str] = []
    seen: set[str] = set()
    for snapshot in (before, after):
        ordered = sorted(snapshot.ranking.values(), key=lambda row: row.rank)
        for row in ordered:
            if row.label not in seen:
                seen.add(row.label)
                labels.append(row.label)

    changes: list[RankChange] = []
    for label in labels:
        earlier = before.ranking.get(label)
        later = after.ranking.get(label)
        rank_delta = (
            earlier.rank - later.rank if earlier is not None and later is not None else None
        )
        score_delta = (
            later.score - earlier.score if earlier is not None and later is not None else None
        )
        changes.append(
            RankChange(
                label=label,
                before=earlier,
                after=later,
                rank_delta=rank_delta,
                score_delta=score_delta,
                status=_status(earlier, later, rank_delta),
            )
        )
    # Sort by the current ranking, then gone labels after, then label.
    changes.sort(
        key=lambda change: (
            change.after.rank if change.after is not None else 10**9,
            change.label,
        )
    )
    ordered_changes = tuple(changes)
    return ScanComparison(
        before=before,
        after=after,
        changes=ordered_changes,
        table=comparison_table(before, after, ordered_changes),
    )


__all__ = [
    "RankChange",
    "RankSnapshot",
    "ScanComparison",
    "ScanSnapshot",
    "compare_scans",
    "comparison_table",
]
