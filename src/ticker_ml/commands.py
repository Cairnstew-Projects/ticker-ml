"""Command handlers for the ticker-ml CLI."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .config import Config
from .data.windows import WindowSpec
from .errors import TickerMLError
from .evaluate import load_checkpoint, predict_split
from .metrics import Metrics
from .metrics import evaluate as evaluate_predictions
from .pipelines import prepare_dataset, run_demo, train_dataset
from .render import metrics_block
from .scanner import ScanSpec, compare_scans, run_scan, ticker_inputs, weights_for
from .sources import available_sources, fetch_prices, fetch_signals
from .train import TrainConfig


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


def cmd_train(args: argparse.Namespace) -> int:
    spec = WindowSpec(
        window=args.window,
        horizon=args.horizon,
        target=args.target,
        features=args.features,
    )
    data = prepare_dataset(
        args.prices,
        args.signals,
        spec=spec,
        frequency=args.frequency,
    )
    config = TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        hidden=args.hidden,
        filters=args.filters,
        kernel=args.kernel,
        device=args.device,
    )
    print(
        f"dataset: {len(data.train)}/{len(data.val)}/{len(data.test)} train/val/test samples "
        f"({len(data.frame)} bars, {len(data.feature_names)} features)"
    )
    result = train_dataset(data, config, out_dir=args.out, name=args.name)
    _print_run(result)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    config = Config.from_env()
    if args.data_dir is not None:
        config = replace(config, data_dir=Path(args.data_dir))
    spec = ScanSpec(
        lookback=args.lookback,
        min_bars=args.min_bars,
        reference_bars=args.reference_bars,
        timeframe=args.timeframe,
        frequency=args.frequency,
        weights=weights_for(args.preset),
        min_dollar_volume=args.min_liquidity,
        top=args.top,
        windows=args.windows,
        max_stale=args.max_stale,
        shortlist=args.shortlist,
        max_correlation=args.max_correlation,
    )
    inputs = (
        ticker_inputs(list(args.tickers), timeframe=args.timeframe, config=config)
        if args.tickers
        else None
    )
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
    print(f"run: {args.run}")
    print(f"split: {args.split}  samples: {len(frame)}")
    print(metrics_block(metrics))
    if args.out is not None:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, date_format="%Y-%m-%dT%H:%M:%SZ")
        print(f"wrote {out}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    run = Path(args.run)
    metrics_path = run / "metrics.json"
    if not metrics_path.is_file():
        raise TickerMLError(f"{metrics_path} not found")
    try:
        payload = json.loads(metrics_path.read_text())
    except json.JSONDecodeError as exc:
        raise TickerMLError(f"{metrics_path}: invalid JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise TickerMLError(f"{metrics_path}: expected a JSON object of split metrics")
    try:
        blocks = {
            split: Metrics.from_dict(payload[split])
            for split in ("train", "val", "test")
            if split in payload
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise TickerMLError(f"{metrics_path}: malformed metrics ({exc})") from exc
    print(f"run: {run}")
    for split, metrics in blocks.items():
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
