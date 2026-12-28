"""Write the files produced by a scanner run."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .scan import ScanResult, TickerRank


def _csv_number(value: float) -> str:
    """CSV-friendly number: NaN becomes an empty cell, not the string ``nan``."""
    if not np.isfinite(value):
        return ""
    return repr(float(value))


def _write_csv(ranks: tuple[TickerRank, ...], path: Path) -> None:
    columns = [
        "rank",
        "label",
        "eligible",
        "score",
        "reasons",
        "liquidity",
        "movement",
        "trend",
        "structure",
        "news",
        "quality",
        "bars",
        "expected_bars",
        "bar_coverage",
        "max_gap_bars",
        "last_close",
        "median_dollar_volume",
        "realized_vol_pct",
        "trend_pct",
        "autocorrelation",
        "max_drawdown_pct",
        "news_coverage",
        "news_breadth",
        "sentiment_mean",
        "sentiment_intensity",
        "sentiment_disagreement",
        "ohlc_completeness",
        "stability_windows",
        "score_mean",
        "score_std",
        "score_min",
        "score_max",
        "start",
        "end",
        "lookback_bars",
        "warnings",
        "signals",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for position, rank in enumerate(ranks, start=1):
            features = rank.features
            stability = rank.stability
            writer.writerow(
                {
                    "rank": position,
                    "label": rank.label,
                    "eligible": rank.eligible,
                    "score": f"{rank.score.total:.2f}",
                    "reasons": "; ".join(rank.reasons),
                    "liquidity": f"{rank.score.liquidity:.3f}",
                    "movement": f"{rank.score.movement:.3f}",
                    "trend": f"{rank.score.trend:.3f}",
                    "structure": f"{rank.score.structure:.3f}",
                    "news": f"{rank.score.news:.3f}",
                    "quality": f"{rank.score.quality:.3f}",
                    "bars": features.bars,
                    "expected_bars": features.expected_bars,
                    "bar_coverage": _csv_number(features.bar_coverage),
                    "max_gap_bars": features.max_gap_bars,
                    "last_close": _csv_number(features.last_close),
                    "median_dollar_volume": _csv_number(features.median_dollar_volume),
                    "realized_vol_pct": _csv_number(features.realized_vol_pct),
                    "trend_pct": _csv_number(features.trend_pct),
                    "autocorrelation": _csv_number(features.autocorrelation),
                    "max_drawdown_pct": _csv_number(features.max_drawdown_pct),
                    "news_coverage": _csv_number(features.news_coverage),
                    "news_breadth": _csv_number(features.news_breadth),
                    "sentiment_mean": _csv_number(features.sentiment_mean),
                    "sentiment_intensity": _csv_number(features.sentiment_intensity),
                    "sentiment_disagreement": _csv_number(features.sentiment_disagreement),
                    "ohlc_completeness": _csv_number(features.ohlc_completeness),
                    "stability_windows": stability.windows if stability is not None else "",
                    "score_mean": (_csv_number(stability.mean) if stability is not None else ""),
                    "score_std": (_csv_number(stability.std) if stability is not None else ""),
                    "score_min": (_csv_number(stability.minimum) if stability is not None else ""),
                    "score_max": (_csv_number(stability.maximum) if stability is not None else ""),
                    "start": features.start.isoformat() if features.start is not None else "",
                    "end": features.end.isoformat() if features.end is not None else "",
                    "lookback_bars": features.lookback_bars,
                    "warnings": "; ".join(features.warnings),
                    "signals": rank.signals is not None,
                }
            )


def write_scan_outputs(run_dir: Path, result: ScanResult) -> None:
    """Write ``scan.json``, shortlist files, and ``ranking.csv``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scan.json").write_text(
        json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n"
    )
    (run_dir / "shortlist.json").write_text(
        json.dumps(result.shortlist.to_dict(), indent=2, allow_nan=False) + "\n"
    )
    (run_dir / "shortlist.txt").write_text(
        "".join(f"{label}\n" for label in result.shortlist.labels)
    )
    _write_csv(result.ranks, run_dir / "ranking.csv")


__all__ = ["write_scan_outputs"]
