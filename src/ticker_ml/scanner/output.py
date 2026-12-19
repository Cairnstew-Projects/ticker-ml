"""Serialization of scanner results to JSON, text, and CSV artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .types import ScanResult, TickerRank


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
        "last_close",
        "median_dollar_volume",
        "realized_vol_pct",
        "trend_pct",
        "autocorrelation",
        "max_drawdown_pct",
        "news_coverage",
        "sentiment_mean",
        "sentiment_intensity",
        "ohlc_completeness",
        "stability_windows",
        "score_mean",
        "score_std",
        "score_min",
        "score_max",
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
                    "last_close": _csv_number(features.last_close),
                    "median_dollar_volume": _csv_number(features.median_dollar_volume),
                    "realized_vol_pct": _csv_number(features.realized_vol_pct),
                    "trend_pct": _csv_number(features.trend_pct),
                    "autocorrelation": _csv_number(features.autocorrelation),
                    "max_drawdown_pct": _csv_number(features.max_drawdown_pct),
                    "news_coverage": _csv_number(features.news_coverage),
                    "sentiment_mean": _csv_number(features.sentiment_mean),
                    "sentiment_intensity": _csv_number(features.sentiment_intensity),
                    "ohlc_completeness": _csv_number(features.ohlc_completeness),
                    "stability_windows": stability.windows if stability is not None else "",
                    "score_mean": (_csv_number(stability.mean) if stability is not None else ""),
                    "score_std": (_csv_number(stability.std) if stability is not None else ""),
                    "score_min": (_csv_number(stability.minimum) if stability is not None else ""),
                    "score_max": (_csv_number(stability.maximum) if stability is not None else ""),
                }
            )


def write_scan_outputs(result: ScanResult) -> None:
    """Write ``scan.json``, ``shortlist.*``, and ``ranking.csv`` for a scan."""
    run_dir = result.run_dir
    (run_dir / "scan.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    (run_dir / "shortlist.json").write_text(json.dumps(result.shortlist.to_dict(), indent=2) + "\n")
    (run_dir / "shortlist.txt").write_text(
        "".join(f"{label}\n" for label in result.shortlist.labels)
    )
    _write_csv(result.ranks, run_dir / "ranking.csv")


__all__ = ["write_scan_outputs"]
