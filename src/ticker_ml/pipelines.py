"""Composable pipelines used by the CLI, examples, and the notebook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from .config import Config, utc_stamp
from .data.frames import PRICE_COLUMNS, align, infer_frequency, load_prices, load_signals
from .data.windows import WindowedData, WindowSpec, build_windows
from .render import comparison_table
from .synthetic import SyntheticSpec, make_series
from .train import RunResult, TrainConfig, train


def _load_aligned(
    prices_path: str | Path,
    signals_path: str | Path | None = None,
    *,
    frequency: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = load_prices(prices_path)
    signals = load_signals(signals_path) if signals_path is not None else None
    return prices, align(prices, signals, frequency=frequency)


def prepare_frame(
    prices_path: str | Path,
    signals_path: str | Path | None = None,
    *,
    frequency: str | None = None,
) -> pd.DataFrame:
    """Load canonical files and align them without building supervised splits."""
    _, frame = _load_aligned(prices_path, signals_path, frequency=frequency)
    return frame


@dataclass(frozen=True, slots=True)
class DataInspection:
    bars: int
    start: pd.Timestamp
    end: pd.Timestamp
    spacing: str
    aligned_rows: int
    news_coverage: float
    missing: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "bars": self.bars,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "spacing": self.spacing,
            "aligned_rows": self.aligned_rows,
            "news_coverage": self.news_coverage,
            "missing": dict(self.missing),
        }


def inspect_prices(
    prices_path: str | Path,
    signals_path: str | Path | None = None,
    *,
    frequency: str | None = None,
) -> DataInspection:
    """Summarise canonical files without building splits or training."""
    prices, frame = _load_aligned(prices_path, signals_path, frequency=frequency)
    signals_missing = frame["signals_missing"].to_numpy(dtype="float64")
    news_coverage = float(1.0 - signals_missing.mean())
    missing = {
        column: float(frame[column].isna().to_numpy(dtype="float64").mean())
        for column in PRICE_COLUMNS
        if column in frame.columns
    }
    return DataInspection(
        bars=len(prices),
        start=cast(pd.Timestamp, pd.Timestamp(str(prices.index.min()))),
        end=cast(pd.Timestamp, pd.Timestamp(str(prices.index.max()))),
        spacing=frequency or infer_frequency(pd.DatetimeIndex(prices.index)),
        aligned_rows=len(frame),
        news_coverage=news_coverage,
        missing=missing,
    )


def prepare_dataset(
    prices_path: str | Path,
    signals_path: str | Path | None = None,
    *,
    spec: WindowSpec | None = None,
    frequency: str | None = None,
) -> WindowedData:
    """Load canonical files, align them, and build the supervised splits."""
    return build_windows(prepare_frame(prices_path, signals_path, frequency=frequency), spec)


def synthetic_dataset(
    *,
    length: int = 4000,
    window: int = 45,
    horizon: int = 1,
    seed: int = 42,
) -> WindowedData:
    """The Week 9 artificial series as a univariate windowed dataset."""
    series = make_series(SyntheticSpec(length=length, seed=seed))
    frame = align(series.rename(columns={"value": "close"}), None)
    spec = WindowSpec(window=window, horizon=horizon, features=("close",))
    return build_windows(frame, spec)


@dataclass(frozen=True, slots=True)
class DemoResult:
    runs: tuple[RunResult, ...]
    table: str
    run_root: Path


def run_demo(
    *,
    length: int = 4000,
    window: int = 45,
    epochs: int = 10,
    models: tuple[str, ...] = ("dense", "cnn", "lstm"),
    seed: int = 42,
    hidden: int = 64,
    filters: int = 32,
    kernel: int = 7,
    out_dir: str | Path | None = None,
) -> DemoResult:
    """Train each architecture on one synthetic dataset and compare test scores."""
    data = synthetic_dataset(length=length, window=window, seed=seed)
    root = Path(out_dir) if out_dir is not None else Path("runs") / f"demo-{utc_stamp()}"
    root.mkdir(parents=True, exist_ok=True)

    runs: list[RunResult] = []
    for name in models:
        config = TrainConfig(
            model=name,
            epochs=epochs,
            seed=seed,
            hidden=hidden,
            filters=filters,
            kernel=kernel,
        )
        runs.append(train(data, config, root / name))
    table = comparison_table([(run.config.model, run.test_metrics) for run in runs])
    (root / "comparison.txt").write_text(table + "\n")
    return DemoResult(runs=tuple(runs), table=table, run_root=root)


def train_dataset(
    data: WindowedData,
    config: TrainConfig,
    *,
    out_dir: str | Path | None = None,
    name: str | None = None,
) -> RunResult:
    """Name a run consistently with the demo layout."""
    if out_dir is None:
        config_obj = Config.from_env()
        label = name or f"{config.model}-{config.seed}-{utc_stamp()}"
        out_dir = config_obj.run_path(label)
    return train(data, config, out_dir)
