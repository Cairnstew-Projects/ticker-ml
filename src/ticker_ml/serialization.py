"""Strict JSON helpers for run artifacts.

Python's :mod:`json` writes ``NaN`` and ``Infinity`` by default, which strict
JSON consumers reject. Metrics can legitimately be undefined (for example MAPE
on an all-zero target), so artifact writers encode them as ``null`` instead.
"""

from __future__ import annotations

import json
import math
from typing import Any


def finite_or_none(value: float) -> float | None:
    """Return a JSON-safe float, or ``None`` for NaN/inf."""
    number = float(value)
    return number if math.isfinite(number) else None


def json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return finite_or_none(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def dumps_strict(
    value: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> str:
    """Serialise ``value`` as strict JSON (non-finite floats become ``null``)."""
    return json.dumps(json_safe(value), indent=indent, sort_keys=sort_keys, allow_nan=False)
