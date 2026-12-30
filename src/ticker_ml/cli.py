"""Command-line interface for ticker-ml."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .commands import (
    cmd_demo,
    cmd_doctor,
    cmd_fetch,
    cmd_inspect,
    cmd_predict,
    cmd_profiles,
    cmd_scan,
    cmd_scan_diff,
    cmd_scan_suite,
    cmd_show,
    cmd_signals,
    cmd_train,
    cmd_walk_forward,
)
from .data.windows import DEFAULT_FEATURES, TARGET_MODES
from .errors import TickerMLError
from .models import MODEL_NAMES
from .scanner import SCAN_PROFILES, WEIGHT_PRESETS
from .train import LOSS_NAMES

MODEL_CHOICES = ", ".join(MODEL_NAMES)


def _model_tuple(raw: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("at least one model name is required")
    unknown = [name for name in names if name not in MODEL_NAMES]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown model(s) {unknown}; choose from {MODEL_CHOICES}")
    return names


def _features_tuple(raw: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("at least one feature name is required")
    return names


def _seeds_tuple(raw: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"seeds must be integers: {raw!r}") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ticker-ml",
        description=(
            "Week 9-inspired time-series forecasting: sliding windows, "
            "dense/CNN/LSTM models, MAPE plus an honest naive baseline."
        ),
    )
    parser.add_argument("--version", action="version", version=f"ticker-ml {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="train all three models on the synthetic series (offline)")
    demo.add_argument("--length", type=int, default=4000)
    demo.add_argument("--window", type=int, default=45)
    demo.add_argument("--epochs", type=int, default=10)
    demo.add_argument("--models", type=_model_tuple, default=MODEL_NAMES)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--hidden", type=int, default=64)
    demo.add_argument("--filters", type=int, default=32)
    demo.add_argument("--kernel", type=int, default=7)
    demo.add_argument("--out", type=Path, default=None)
    demo.set_defaults(func=cmd_demo)

    fetch = sub.add_parser("fetch", help="fetch a canonical prices CSV via tickerkit")
    fetch.add_argument("ticker")
    fetch.add_argument("--timeframe", default="1h", help="tickerkit history interval (default 1h)")
    fetch.add_argument("--start", default=None, help="ISO-8601 start (depth is what `start` buys)")
    fetch.add_argument("--end", default=None, help="ISO-8601 end")
    fetch.add_argument("--out", type=Path, default=None)
    fetch.set_defaults(func=cmd_fetch)

    signals = sub.add_parser(
        "signals",
        help="fetch canonical sentiment JSONL via ticker-news-signals history",
    )
    signals.add_argument("ticker")
    signals.add_argument("--start", required=True, help="inclusive start date, e.g. 2026-01-01")
    signals.add_argument("--end", required=True, help="inclusive end date")
    signals.add_argument("--granularity", choices=("hour", "day"), default="hour")
    signals.add_argument("--out", type=Path, default=None)
    signals.set_defaults(func=cmd_signals)

    inspect = sub.add_parser(
        "inspect",
        help="summarise canonical files before training (spacing, rows, news coverage)",
    )
    inspect.add_argument("--prices", type=Path, required=True)
    inspect.add_argument("--signals", type=Path, default=None)
    inspect.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    inspect.add_argument("--json", action="store_true", help="print the summary as JSON")
    inspect.set_defaults(func=cmd_inspect)

    train = sub.add_parser("train", help="train one model on canonical files")
    train.add_argument("--prices", type=Path, required=True)
    train.add_argument("--signals", type=Path, default=None)
    train.add_argument("--model", choices=MODEL_NAMES, default="lstm")
    train.add_argument("--window", type=int, default=45)
    train.add_argument("--horizon", type=int, default=1)
    train.add_argument(
        "--target",
        default="close",
        help="frame column to forecast; need not be one of --features (default close)",
    )
    train.add_argument("--features", type=_features_tuple, default=DEFAULT_FEATURES)
    train.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
        help="chronological train split fraction (default 0.7)",
    )
    train.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="chronological validation split fraction (default 0.15)",
    )
    train.add_argument(
        "--test-fraction",
        type=float,
        default=0.15,
        help="chronological test split fraction (default 0.15)",
    )
    train.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    train.add_argument(
        "--target-mode",
        choices=TARGET_MODES,
        default="delta",
        help="target framing: level, delta, or log ratio from the last bar (default delta)",
    )
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--hidden", type=int, default=64)
    train.add_argument("--filters", type=int, default=32)
    train.add_argument("--kernel", type=int, default=7)
    train.add_argument("--device", default="cpu")
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--dropout", type=float, default=0.0)
    train.add_argument("--grad-clip", type=float, default=0.0)
    train.add_argument(
        "--loss",
        choices=LOSS_NAMES,
        default="huber",
        help="training loss: huber (default), mse, or mae",
    )
    train.add_argument("--out", type=Path, default=None)
    train.add_argument("--name", default=None, help="run directory name under runs/")
    train.set_defaults(func=cmd_train)

    walk = sub.add_parser(
        "walk-forward",
        help="train and score one model across contiguous walk-forward folds",
    )
    walk.add_argument("--prices", type=Path, required=True)
    walk.add_argument("--signals", type=Path, default=None)
    walk.add_argument("--model", choices=MODEL_NAMES, default="lstm")
    walk.add_argument("--window", type=int, default=45)
    walk.add_argument("--horizon", type=int, default=1)
    walk.add_argument(
        "--target",
        default="close",
        help="frame column to forecast; need not be one of --features (default close)",
    )
    walk.add_argument("--features", type=_features_tuple, default=DEFAULT_FEATURES)
    walk.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    walk.add_argument(
        "--target-mode",
        choices=TARGET_MODES,
        default="delta",
        help="target framing: level, delta, or log ratio from the last bar (default delta)",
    )
    walk.add_argument("--folds", type=int, default=4)
    walk.add_argument("--val-bars", type=int, default=500)
    walk.add_argument("--min-train-bars", type=int, default=2000)
    walk.add_argument(
        "--train-bars",
        type=int,
        default=None,
        help="rolling training window in bars (default: expanding from the start)",
    )
    walk.add_argument(
        "--purge-bars",
        type=int,
        default=None,
        help="gap between segments in bars (default: window + horizon)",
    )
    walk.add_argument(
        "--seeds",
        type=_seeds_tuple,
        default=(42,),
        help="comma-separated seeds to repeat every fold (default 42)",
    )
    walk.add_argument("--epochs", type=int, default=30)
    walk.add_argument("--batch-size", type=int, default=64)
    walk.add_argument("--learning-rate", type=float, default=1e-3)
    walk.add_argument("--patience", type=int, default=5)
    walk.add_argument("--hidden", type=int, default=64)
    walk.add_argument("--filters", type=int, default=32)
    walk.add_argument("--kernel", type=int, default=7)
    walk.add_argument("--device", default="cpu")
    walk.add_argument("--weight-decay", type=float, default=0.0)
    walk.add_argument("--dropout", type=float, default=0.0)
    walk.add_argument("--grad-clip", type=float, default=0.0)
    walk.add_argument(
        "--loss",
        choices=LOSS_NAMES,
        default="huber",
        help="training loss: huber (default), mse, or mae",
    )
    walk.add_argument("--out", type=Path, default=None)
    walk.add_argument("--json", action="store_true", help="print the full payload as JSON")
    walk.set_defaults(func=cmd_walk_forward)

    scan = sub.add_parser(
        "scan",
        help="rank a universe of tickers by a transparent tradeability score",
    )
    scan.add_argument("tickers", nargs="*", help="explicit tickers; omit to scan --data-dir")
    scan.add_argument(
        "--timeframe", default="1h", help="bar timeframe used for discovery (default 1h)"
    )
    scan.add_argument(
        "--data-dir", type=Path, default=None, help="canonical files (default: env/config)"
    )
    scan.add_argument(
        "--lookback",
        type=int,
        default=None,
        help="trailing bars per feature (default 168, or the profile's value)",
    )
    scan.add_argument(
        "--min-bars",
        type=int,
        default=None,
        help="eligibility floor (default 200, or the profile's value)",
    )
    scan.add_argument(
        "--reference-bars",
        type=int,
        default=None,
        help="bars for full quality credit (default 720, or the profile's value)",
    )
    weighting = scan.add_mutually_exclusive_group()
    weighting.add_argument(
        "--profile",
        choices=tuple(SCAN_PROFILES),
        default=None,
        help="strategy profile supplying weights, lookback, and gates (see `ticker-ml profiles`)",
    )
    weighting.add_argument(
        "--preset",
        choices=tuple(WEIGHT_PRESETS),
        default=None,
        help="component weighting preset only (default balanced)",
    )
    scan.add_argument(
        "--min-liquidity",
        type=float,
        default=None,
        metavar="USD",
        help="drop tickers whose median dollar volume is below this floor",
    )
    scan.add_argument(
        "--top",
        type=int,
        default=None,
        help="show only the best N rows (files keep the full ranking)",
    )
    scan.add_argument(
        "--windows",
        type=int,
        default=None,
        help="score this many non-overlapping trailing windows for stability "
        "(default 1, or the profile's value)",
    )
    scan.add_argument(
        "--max-stale",
        default=None,
        metavar="DURATION",
        help="skip tickers whose last bar is older than this (e.g. 36h, 2d)",
    )
    scan.add_argument(
        "--shortlist",
        type=int,
        default=None,
        metavar="N",
        help="keep up to N eligible tickers in shortlist.json/.txt",
    )
    scan.add_argument(
        "--max-correlation",
        type=float,
        default=None,
        metavar="R",
        help="skip shortlist candidates with |return correlation| above R (0-1)",
    )
    scan.add_argument("--as-of", default=None, help="ignore bars after this ISO-8601 timestamp")
    scan.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    scan.add_argument(
        "--json", action="store_true", help="print the full payload instead of the table"
    )
    scan.add_argument(
        "--out", type=Path, default=None, help="scan directory (default: runs/scans/...)"
    )
    scan.set_defaults(func=cmd_scan)

    suite = sub.add_parser(
        "scan-suite",
        help="run every registered scanner profile over one universe and save JSON results",
    )
    suite.add_argument("tickers", nargs="*", help="explicit tickers; omit to scan --data-dir")
    suite.add_argument(
        "--timeframe", default="1h", help="bar timeframe used for discovery (default 1h)"
    )
    suite.add_argument(
        "--data-dir", type=Path, default=None, help="canonical files (default: env/config)"
    )
    suite.add_argument(
        "--profiles",
        default=None,
        help="comma-separated profile names (default: every profile in SCAN_PROFILES)",
    )
    suite.add_argument("--as-of", default=None, help="ignore bars after this ISO-8601 timestamp")
    suite.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    suite.add_argument(
        "--out",
        type=Path,
        default=None,
        help="suite directory (default: runs/scans/suite-<stamp>)",
    )
    suite.add_argument("--json", action="store_true", help="print the suite payload as JSON")
    suite.set_defaults(func=cmd_scan_suite)

    scan_diff = sub.add_parser(
        "scan-diff", help="compare two saved scan runs (rank movement, entrants, exits)"
    )
    scan_diff.add_argument("before", type=Path, help="earlier scan directory or scan.json")
    scan_diff.add_argument("after", type=Path, help="later scan directory or scan.json")
    scan_diff.add_argument("--json", action="store_true", help="print JSON instead of the table")
    scan_diff.set_defaults(func=cmd_scan_diff)

    predict = sub.add_parser(
        "predict", help="reload a saved run and score or export predictions for one split"
    )
    predict.add_argument("--run", type=Path, required=True)
    predict.add_argument("--prices", type=Path, required=True)
    predict.add_argument("--signals", type=Path, default=None)
    predict.add_argument("--split", choices=("train", "val", "test"), default="test")
    predict.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    predict.add_argument("--out", type=Path, default=None, help="write predictions as CSV")
    predict.add_argument("--json", action="store_true", help="print metrics as JSON")
    predict.set_defaults(func=cmd_predict)

    profiles = sub.add_parser(
        "profiles", help="list the named scanner profiles and their strategy defaults"
    )
    profiles.add_argument("--json", action="store_true", help="print the profiles as JSON")
    profiles.set_defaults(func=cmd_profiles)

    show = sub.add_parser("show", help="print a saved run's metrics")
    show.add_argument("--run", type=Path, required=True)
    show.add_argument("--json", action="store_true", help="print the saved metrics as JSON")
    show.set_defaults(func=cmd_show)

    doctor = sub.add_parser("doctor", help="report versions, paths, and sibling CLIs")
    doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (TickerMLError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        print("interrupted", file=sys.stderr)
        return 130


__all__ = ["build_parser", "main"]
