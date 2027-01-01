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
from .metrics import BaselineSkills, Metrics
from .metrics import evaluate as evaluate_predictions
from .pipelines import (
    inspect_prices,
    prepare_dataset,
    prepare_frame,
    run_demo,
    train_dataset,
)
from .render import baselines_line, metrics_block
from .scanner import (
    SCAN_PROFILES,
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
from .train import RunResult, TrainConfig
from .walkforward import WalkForwardSpec, walk_forward, walkforward_table


def _print_run(result: RunResult) -> None:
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
    print("\ntest reference baselines (fit on train):")
    print(baselines_line(result.baselines))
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
                ("min_news_coverage", args.min_news_coverage),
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
        min_news_coverage=args.min_news_coverage,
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
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TickerMLError(f"{metrics_path}: cannot read metrics ({exc})") from exc
    if not isinstance(payload, dict):
        raise TickerMLError(f"{metrics_path}: expected a JSON object")
    metrics_by_split: dict[str, Metrics] = {}
    for split in ("train", "val", "test"):
        if split in payload:
            entry = payload[split]
            if not isinstance(entry, dict):
                raise TickerMLError(f"{metrics_path}: {split} metrics must be an object")
            try:
                metrics_by_split[split] = Metrics.from_dict(entry)
            except (KeyError, OverflowError, TypeError, ValueError) as exc:
                raise TickerMLError(f"{metrics_path}: invalid {split} metrics ({exc})") from exc
    baselines: BaselineSkills | None = None
    run_path = run / "run.json"
    if run_path.is_file():
        try:
            manifest = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TickerMLError(f"{run_path}: cannot read run metadata ({exc})") from exc
        if not isinstance(manifest, dict):
            raise TickerMLError(f"{run_path}: expected a JSON object")
        baseline_entry = manifest.get("baselines")
        if baseline_entry is not None:
            if not isinstance(baseline_entry, dict):
                raise TickerMLError(f"{run_path}: baselines must be an object")
            try:
                baselines = BaselineSkills.from_dict(baseline_entry)
            except (KeyError, OverflowError, TypeError, ValueError) as exc:
                raise TickerMLError(f"{run_path}: invalid baselines ({exc})") from exc
    if args.json:
        if baselines is not None:
            payload["baselines"] = baselines.to_dict()
        print(json.dumps(payload, indent=2))
        return 0
    print(f"run: {run}")
    for split, metrics in metrics_by_split.items():
        print(f"\n{split}:")
        print(metrics_block(metrics))
    if baselines is not None:
        print("\ntest reference baselines (fit on train):")
        print(baselines_line(baselines))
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


__all__ = [
    "cmd_demo",
    "cmd_doctor",
    "cmd_fetch",
    "cmd_inspect",
    "cmd_predict",
    "cmd_profiles",
    "cmd_scan",
    "cmd_scan_diff",
    "cmd_scan_suite",
    "cmd_show",
    "cmd_signals",
    "cmd_train",
    "cmd_walk_forward",
]
