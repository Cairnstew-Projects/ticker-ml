"""Command-line interface for ticker-ml."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .config import Config
from .data.windows import DEFAULT_FEATURES, TARGET_MODES, WindowSpec
from .errors import TickerMLError
from .evaluate import load_checkpoint, predict_split
from .metrics import Metrics
from .metrics import evaluate as evaluate_predictions
from .models import MODEL_NAMES
from .pipelines import (
    inspect_prices,
    prepare_dataset,
    prepare_frame,
    run_demo,
    train_dataset,
)
from .render import metrics_block
from .scanner import (
    SCAN_PROFILES,
    WEIGHT_PRESETS,
    ScanSpec,
    TickerInput,
    compare_scans,
    profiles_table,
    run_profile_suite,
    run_scan,
    suite_table,
    ticker_inputs,
    weights_for,
)
from .sources import available_sources, fetch_prices, fetch_signals
from .train import LOSS_NAMES, TrainConfig
from .walkforward import WalkForwardSpec, walk_forward, walkforward_table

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


def _print_run(result) -> None:  # type: ignore[no-untyped-def]
    print(f"run: {result.run_dir}")
    print(f"model: {result.config.model}  parameters: {result.parameter_count}")
    for split in ("train", "val", "test"):
        print(f"\n{split}:")
        print(metrics_block(result.metrics[split]))


def cmd_demo(args: argparse.Namespace) -> int:
    result = run_demo(
        length=args.length,
        window=args.window,
        epochs=args.epochs,
        models=args.models,
        seed=args.seed,
        hidden=args.hidden,
        filters=args.filters,
        kernel=args.kernel,
        out_dir=args.out,
    )
    print(f"runs: {result.run_root}")
    print(f"samples: {args.length} steps, window {args.window}, seed {args.seed}")
    print()
    print(result.table)
    print("\nskill > 0 beats the naive persistence forecast; <= 0 does not.")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    result = fetch_prices(
        args.ticker,
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        out=args.out,
    )
    first = result.frame.index.min()
    last = result.frame.index.max()
    print(f"wrote {result.path} ({len(result.frame)} bars, {first} -> {last})")
    return 0


def cmd_signals(args: argparse.Namespace) -> int:
    result = fetch_signals(
        args.ticker,
        start=args.start,
        end=args.end,
        granularity=args.granularity,
        out=args.out,
    )
    print(f"wrote {result.path} ({len(result.frame)} vectors)")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    report = inspect_prices(args.prices, args.signals, frequency=args.frequency)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(f"prices: {report.bars} bars, {report.start.isoformat()} -> {report.end.isoformat()}")
    print(f"spacing: {report.spacing}")
    print(
        f"gaps: {report.gap_count} "
        f"(missing {report.missing_bars} bars, largest {report.max_gap_bars} bars)"
    )
    print(f"aligned rows: {report.aligned_rows}")
    print(f"news coverage: {report.news_coverage * 100.0:.1f}% of bars")
    if report.news_coverage == 0.0:
        print("  sentiment columns are neutral: no news vectors overlap the price bars")
    missing = [
        f"{column}={share * 100.0:.1f}%" for column, share in report.missing.items() if share > 0
    ]
    print(f"missing cells: {', '.join(missing) if missing else 'none'}")
    return 0


def _train_config_from_args(args: argparse.Namespace, *, seed: int) -> TrainConfig:
    return TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=seed,
        hidden=args.hidden,
        filters=args.filters,
        kernel=args.kernel,
        device=args.device,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        grad_clip=args.grad_clip,
        loss=args.loss,
    )


def cmd_train(args: argparse.Namespace) -> int:
    spec = WindowSpec(
        window=args.window,
        horizon=args.horizon,
        target=args.target,
        features=args.features,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        target_mode=args.target_mode,
    )
    data = prepare_dataset(
        args.prices,
        args.signals,
        spec=spec,
        frequency=args.frequency,
    )
    config = _train_config_from_args(args, seed=args.seed)
    print(
        f"dataset: {len(data.train)}/{len(data.val)}/{len(data.test)} train/val/test samples "
        f"({len(data.frame)} bars, {len(data.feature_names)} features)"
    )
    result = train_dataset(data, config, out_dir=args.out, name=args.name)
    _print_run(result)
    return 0


def cmd_walk_forward(args: argparse.Namespace) -> int:
    spec = WindowSpec(
        window=args.window,
        horizon=args.horizon,
        target=args.target,
        features=args.features,
        target_mode=args.target_mode,
    )
    frame = prepare_frame(args.prices, args.signals, frequency=args.frequency)
    config = _train_config_from_args(args, seed=42)
    wf_spec = WalkForwardSpec(
        folds=args.folds,
        val_bars=args.val_bars,
        min_train_bars=args.min_train_bars,
        train_bars=args.train_bars,
        purge_bars=args.purge_bars,
    )
    result = walk_forward(
        frame,
        spec,
        config,
        wf_spec=wf_spec,
        seeds=args.seeds,
        out_dir=args.out,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(walkforward_table(result))
    print(f"\nrun: {result.out_dir}")
    return 0


def _scan_spec_from_args(args: argparse.Namespace) -> ScanSpec:
    """Resolve a scan spec from a profile (if any) plus explicit CLI overrides."""
    if args.profile:
        overrides = {
            key: value
            for key, value in (
                ("lookback", args.lookback),
                ("min_bars", args.min_bars),
                ("reference_bars", args.reference_bars),
                ("windows", args.windows),
                ("min_dollar_volume", args.min_liquidity),
                ("max_stale", args.max_stale),
                ("shortlist", args.shortlist),
                ("max_correlation", args.max_correlation),
                ("top", args.top),
            )
            if value is not None
        }
        return ScanSpec.from_profile(
            args.profile,
            timeframe=args.timeframe,
            frequency=args.frequency,
            **overrides,
        )
    return ScanSpec(
        lookback=args.lookback if args.lookback is not None else 168,
        min_bars=args.min_bars if args.min_bars is not None else 200,
        reference_bars=args.reference_bars if args.reference_bars is not None else 720,
        timeframe=args.timeframe,
        frequency=args.frequency,
        weights=weights_for(args.preset or "balanced"),
        min_dollar_volume=args.min_liquidity,
        top=args.top,
        windows=args.windows if args.windows is not None else 1,
        max_stale=args.max_stale,
        shortlist=args.shortlist,
        max_correlation=args.max_correlation,
    )


def _scan_context_from_args(
    args: argparse.Namespace,
) -> tuple[Config, tuple[TickerInput, ...] | None]:
    config = Config.from_env()
    if args.data_dir is not None:
        config = replace(config, data_dir=Path(args.data_dir))
    inputs = (
        ticker_inputs(list(args.tickers), timeframe=args.timeframe, config=config)
        if args.tickers
        else None
    )
    return config, inputs


def cmd_scan(args: argparse.Namespace) -> int:
    config, inputs = _scan_context_from_args(args)
    spec = _scan_spec_from_args(args)
    result = run_scan(
        inputs,
        spec=spec,
        data_dir=config.data_dir,
        out_dir=args.out,
        as_of=args.as_of,
        config=config,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(
        f"scan: {len(result.ranks)} ticker(s), {result.spec.timeframe} bars, "
        f"lookback {result.spec.lookback}, {len(result.errors)} error(s)"
    )
    print(result.table)
    print(f"\nrun: {result.run_dir}")
    return 0


def cmd_scan_suite(args: argparse.Namespace) -> int:
    config, inputs = _scan_context_from_args(args)
    selected = (
        tuple(part.strip() for part in args.profiles.split(",") if part.strip())
        if args.profiles
        else None
    )
    result = run_profile_suite(
        inputs,
        profiles=selected,
        timeframe=args.timeframe,
        frequency=args.frequency,
        data_dir=config.data_dir,
        out_dir=args.out,
        as_of=args.as_of,
        config=config,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(suite_table(result))
        print(f"\nrun: {result.out_dir}")
    return 1 if result.failed else 0


def cmd_scan_diff(args: argparse.Namespace) -> int:
    comparison = compare_scans(args.before, args.after)
    if args.json:
        print(json.dumps(comparison.to_dict(), indent=2))
        return 0
    print(comparison.table)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    checkpoint = load_checkpoint(args.run)
    data = prepare_dataset(
        args.prices,
        args.signals,
        spec=checkpoint.spec,
        frequency=args.frequency,
    )
    split = {"train": data.train, "val": data.val, "test": data.test}[args.split]
    frame = predict_split(checkpoint, split)
    metrics = evaluate_predictions(split.y, frame["predicted"].to_numpy(), split.last_observed)
    out: Path | None = None
    if args.out is not None:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, date_format="%Y-%m-%dT%H:%M:%SZ")
    if args.json:
        print(
            json.dumps(
                {
                    "run": str(args.run),
                    "split": args.split,
                    "samples": len(frame),
                    "metrics": metrics.to_dict(),
                    "out": str(out) if out is not None else None,
                },
                indent=2,
            )
        )
        return 0
    print(f"run: {args.run}")
    print(f"split: {args.split}  samples: {len(frame)}")
    print(metrics_block(metrics))
    if out is not None:
        print(f"wrote {out}")
    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    profiles = list(SCAN_PROFILES.values())
    if args.json:
        print(json.dumps([profile.to_dict() for profile in profiles], indent=2))
        return 0
    print(profiles_table(profiles))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    run = Path(args.run)
    metrics_path = run / "metrics.json"
    if not metrics_path.is_file():
        raise TickerMLError(f"{metrics_path} not found")
    try:
        payload = json.loads(metrics_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TickerMLError(f"{metrics_path}: cannot read metrics ({exc})") from exc
    if not isinstance(payload, dict):
        raise TickerMLError(f"{metrics_path}: expected a JSON object")
    print(f"run: {run}")
    for split in ("train", "val", "test"):
        if split in payload:
            entry = payload[split]
            if not isinstance(entry, dict):
                raise TickerMLError(f"{metrics_path}: {split} metrics must be an object")
            try:
                metrics = Metrics.from_dict(entry)
            except (KeyError, OverflowError, TypeError, ValueError) as exc:
                raise TickerMLError(f"{metrics_path}: invalid {split} metrics ({exc})") from exc
            print(f"\n{split}:")
            print(metrics_block(metrics))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    config = Config.from_env()
    sources = available_sources(config)
    print(f"ticker-ml {__version__}")
    print(f"python {sys.version.split()[0]}")
    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    print(f"numpy {np.__version__}")
    print(f"data dir: {config.data_dir.resolve()} (exists={config.data_dir.is_dir()})")
    print(f"runs dir: {config.runs_dir.resolve()} (exists={config.runs_dir.is_dir()})")
    for name, path in sources.items():
        print(f"{name}: {path or 'NOT FOUND'}")
    print("\nthe default test suite is offline; `live` tests need both sources and the network.")
    return 0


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
        help="feature column to forecast; must appear in --features (default close)",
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
        help="forecast the raw level or the delta from the last observed bar (default delta)",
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
        help="feature column to forecast; must appear in --features (default close)",
    )
    walk.add_argument("--features", type=_features_tuple, default=DEFAULT_FEATURES)
    walk.add_argument("--frequency", default=None, help="floor frequency (default: infer)")
    walk.add_argument(
        "--target-mode",
        choices=TARGET_MODES,
        default="delta",
        help="forecast the raw level or the delta from the last observed bar (default delta)",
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
