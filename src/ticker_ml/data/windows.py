"""Sliding-window construction and chronological splits.

The Week 9 recipe: use ``window`` previous steps to predict the value
``horizon`` steps ahead. Windows are built **inside** each contiguous split, so
no sample straddles the train/validation/test boundary and no future value
leaks into a training input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataContractError

DEFAULT_FEATURES = (
    "close",
    "close_return",
    "sentiment_score",
    "article_count",
    "novelty_flag",
    "signals_missing",
)

TARGET_MODES = ("level", "delta", "log")


@dataclass(frozen=True, slots=True)
class WindowSpec:
    window: int = 45
    horizon: int = 1
    target: str = "close"
    features: tuple[str, ...] = DEFAULT_FEATURES
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    target_mode: str = "delta"

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be at least 1")
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1")
        if self.target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode must be one of {TARGET_MODES}; got {self.target_mode!r}")
        if not self.features:
            raise ValueError("at least one feature is required")
        if len(set(self.features)) != len(self.features):
            raise ValueError(f"duplicate feature names: {self.features}")
        fractions = (self.train_fraction, self.val_fraction, self.test_fraction)
        if not all(math.isfinite(value) for value in fractions):
            raise ValueError("split fractions must be finite numbers")
        total = sum(fractions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1.0; got {total}")
        if min(self.train_fraction, self.val_fraction, self.test_fraction) <= 0:
            raise ValueError("every split fraction must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "horizon": self.horizon,
            "target": self.target,
            "features": list(self.features),
            "train_fraction": self.train_fraction,
            "val_fraction": self.val_fraction,
            "test_fraction": self.test_fraction,
            "target_mode": self.target_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WindowSpec:
        # Checkpoints saved before `target_mode` existed forecast the raw level;
        # defaulting a missing key to "level" keeps those runs reproducible.
        return cls(
            window=int(data["window"]),
            horizon=int(data["horizon"]),
            target=str(data["target"]),
            features=tuple(str(f) for f in data["features"]),
            train_fraction=float(data["train_fraction"]),
            val_fraction=float(data["val_fraction"]),
            test_fraction=float(data["test_fraction"]),
            target_mode=str(data.get("target_mode", "level")),
        )


@dataclass(frozen=True, slots=True)
class Split:
    """Supervised tensors for one contiguous slice of the series."""

    X: np.ndarray
    y: np.ndarray
    last_observed: np.ndarray
    timestamps: pd.DatetimeIndex
    name: str = "split"

    def __post_init__(self) -> None:
        n = self.X.shape[0]
        if self.X.ndim != 3:
            raise ValueError(f"{self.name}: X must be (samples, window, features)")
        if self.y.shape != (n,) or self.last_observed.shape != (n,):
            raise ValueError(f"{self.name}: y/last_observed must be ({n},)")
        if len(self.timestamps) != n:
            raise ValueError(f"{self.name}: timestamps must have {n} entries")

    def __len__(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True, slots=True)
class WindowedData:
    spec: WindowSpec
    feature_names: tuple[str, ...]
    train: Split
    val: Split
    test: Split
    frame: pd.DataFrame
    prices_meta: dict[str, Any] | None = None
    signals_meta: dict[str, Any] | None = None


def frame_meta(frame: pd.DataFrame, key: str) -> dict[str, Any] | None:
    """Return one sidecar provenance block attached to an aligned frame."""
    value = frame.attrs.get(key)
    return value if isinstance(value, dict) else None


def make_split(frame: pd.DataFrame, spec: WindowSpec, name: str = "split") -> Split:
    """Build supervised windows from one contiguous frame slice.

    The target column may be fed to the model as an input feature, but it does
    not have to be: the target series is read independently so stationary
    feature sets can forecast a non-stationary level such as raw ``close``.
    """
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    values = frame.loc[:, list(spec.features)].to_numpy(dtype=np.float64)
    target_series = frame.loc[:, spec.target].to_numpy(dtype=np.float64)
    needed = spec.window + spec.horizon
    if len(frame) < needed:
        raise DataContractError(
            f"{name} split has {len(frame)} row(s); need at least {needed} "
            f"(window={spec.window}, horizon={spec.horizon})"
        )

    sample_count = len(frame) - needed + 1
    positions = np.arange(sample_count)
    X = np.stack([values[i : i + spec.window] for i in range(sample_count)])
    y = target_series[positions + spec.window + spec.horizon - 1].astype(np.float64, copy=False)
    last = target_series[positions + spec.window - 1].astype(np.float64, copy=False)
    index = pd.DatetimeIndex(frame.index)
    timestamps = index[spec.window + spec.horizon - 1 :][:sample_count]
    timestamps.name = "timestamp"
    return Split(X=X, y=y, last_observed=last, timestamps=timestamps, name=name)


def validate_frame(frame: pd.DataFrame, spec: WindowSpec) -> pd.DataFrame:
    """Validate a feature frame against ``spec`` and return it time-sorted."""
    missing = [name for name in (*spec.features, spec.target) if name not in frame.columns]
    if missing:
        raise DataContractError(f"frame is missing required column(s): {missing}")
    if frame.empty:
        raise DataContractError("frame is empty")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise DataContractError("frame index must be a DatetimeIndex")
    ordered = frame.sort_index()
    if ordered.index.has_duplicates:
        raise DataContractError("frame index contains duplicate timestamps")
    non_finite: dict[str, int] = {}
    for column in dict.fromkeys((*spec.features, spec.target)):
        values = np.asarray(pd.to_numeric(ordered[column], errors="coerce"), dtype=np.float64)
        count = int((~np.isfinite(values)).sum())
        if count:
            non_finite[column] = count
    if non_finite:
        raise DataContractError(
            f"feature/target column(s) {non_finite} contain non-finite values; use causal "
            "derived columns (e.g. volume_zscore_24, bar_range) or remove incomplete raw "
            "columns from --features"
        )
    return ordered


def build_windows(frame: pd.DataFrame, spec: WindowSpec | None = None) -> WindowedData:
    """Turn a feature frame into train/validation/test supervised splits."""
    spec = spec or WindowSpec()
    ordered = validate_frame(frame, spec)

    n = len(ordered)
    train_end = int(n * spec.train_fraction)
    val_end = train_end + int(n * spec.val_fraction)
    slices = {
        "train": ordered.iloc[:train_end],
        "val": ordered.iloc[train_end:val_end],
        "test": ordered.iloc[val_end:],
    }

    needed = spec.window + spec.horizon
    counts = {name: len(part) for name, part in slices.items()}
    short = {name: count for name, count in counts.items() if count < needed}
    if short:
        raise DataContractError(
            f"split(s) too short for window={spec.window}, horizon={spec.horizon}: {short} "
            f"(total rows={n}; need at least {needed} per split — fetch a longer history)"
        )

    return WindowedData(
        spec=spec,
        feature_names=tuple(spec.features),
        train=make_split(slices["train"], spec, "train"),
        val=make_split(slices["val"], spec, "val"),
        test=make_split(slices["test"], spec, "test"),
        frame=ordered,
        prices_meta=frame_meta(frame, "prices_meta"),
        signals_meta=frame_meta(frame, "signals_meta"),
    )
