"""Command-line entry point for ticker-ml.

The parser lives in :mod:`ticker_ml.cli_parser` and the handlers in
:mod:`ticker_ml.commands`; this module owns error-to-exit-code translation.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from .cli_parser import build_parser
from .commands import (
    cmd_demo,
    cmd_doctor,
    cmd_fetch,
    cmd_predict,
    cmd_scan,
    cmd_scan_diff,
    cmd_show,
    cmd_signals,
    cmd_train,
)
from .errors import TickerMLError


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (TickerMLError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        print("interrupted", file=sys.stderr)
        return 130


__all__ = [
    "build_parser",
    "cmd_demo",
    "cmd_doctor",
    "cmd_fetch",
    "cmd_predict",
    "cmd_scan",
    "cmd_scan_diff",
    "cmd_show",
    "cmd_signals",
    "cmd_train",
    "main",
]
