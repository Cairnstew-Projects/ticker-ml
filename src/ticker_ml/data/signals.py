"""Canonical signals JSONL parser, loader, and writer."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataContractError
from .contract import SIGNAL_COLUMNS, SIGNAL_FIELDS, TIMESTAMP_COLUMN, utc_index


def parse_signal_records(text: str, *, source: str) -> list[dict[str, Any]]:
    """Parse NDJSON signal vectors and validate each record's contract fields."""
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataContractError(f"{source}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(record, dict):
            raise DataContractError(f"{source}:{lineno}: expected a JSON object")
        missing = [field for field in SIGNAL_FIELDS if field not in record]
        if missing:
            raise DataContractError(f"{source}:{lineno}: missing field(s) {missing}")
        records.append(record)
    return records


def signal_frame_from_records(records: Iterable[dict[str, Any]], *, source: str) -> pd.DataFrame:
    """Validate JSONL signal records and build the canonical UTC-indexed frame."""
    items = list(records)
    if not items:
        raise DataContractError(f"{source}: contains no signal vectors")
    for position, record in enumerate(items, start=1):
        if not isinstance(record, dict):
            raise DataContractError(f"{source}: record {position}: expected a JSON object")
        missing = [field for field in SIGNAL_FIELDS if field not in record]
        if missing:
            raise DataContractError(f"{source}: record {position}: missing field(s) {missing}")

    frame = pd.DataFrame.from_records(items)
    for column in ("sentiment_score", "article_count"):
        try:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            values = np.asarray(numeric, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataContractError(f"{source}: invalid {column} values ({exc})") from exc
        invalid = int(np.count_nonzero(~np.isfinite(values)))
        if invalid:
            raise DataContractError(
                f"{source}: {invalid} record(s) have a non-numeric or non-finite {column}"
            )
        frame[column] = numeric
    novelty = frame["novelty_flag"]
    invalid_flags = sum(1 for value in novelty.tolist() if not isinstance(value, (bool, np.bool_)))
    if invalid_flags:
        raise DataContractError(
            f"{source}: {invalid_flags} record(s) have a non-boolean novelty_flag"
        )
    frame["novelty_flag"] = novelty.astype(bool)
    frame.index = utc_index(frame.pop(TIMESTAMP_COLUMN), source=source)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame.loc[:, list(SIGNAL_COLUMNS)]


def load_signals(path: str | Path) -> pd.DataFrame:
    """Read canonical JSONL signal vectors into a UTC-indexed frame.

    The frame has ``sentiment_score``, ``article_count``, and ``novelty_flag``
    columns; ``ticker`` is kept as an attribute (``frame.attrs["ticker"]``) but
    not as a column, because one file is expected to describe one ticker.
    """
    path = Path(path)
    if not path.is_file():
        raise DataContractError(f"signals file not found: {path}")
    records = parse_signal_records(path.read_text(), source=str(path))
    out = signal_frame_from_records(records, source=str(path))
    tickers = sorted({str(record["ticker"]) for record in records})
    out.attrs["ticker"] = tickers[0] if len(tickers) == 1 else None
    out.attrs["tickers"] = tickers
    return out


def write_signals(records: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Write already-validated canonical records to JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, sort_keys=True) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return path


__all__ = [
    "load_signals",
    "parse_signal_records",
    "signal_frame_from_records",
    "write_signals",
]
