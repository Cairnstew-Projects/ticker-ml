"""Reload a saved run and predict a split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .data.scale import Normalizer
from .data.windows import Split, WindowedData, WindowSpec
from .errors import TickerMLError
from .models import build_model


@dataclass(frozen=True, slots=True)
class Checkpoint:
    model: torch.nn.Module
    config: dict[str, Any]
    spec: WindowSpec
    feature_names: tuple[str, ...]
    normalizer: Normalizer

    @property
    def model_name(self) -> str:
        return str(self.config["model"])


def load_checkpoint(run_dir: str | Path) -> Checkpoint:
    run_dir = Path(run_dir)
    path = run_dir / "model.pt"
    if not path.is_file():
        raise TickerMLError(f"no model.pt in {run_dir}; run `ticker-ml train` first")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise TickerMLError(f"{path}: could not load checkpoint ({exc})") from exc
    if not isinstance(payload, dict):
        raise TickerMLError(f"{path}: checkpoint payload must be a mapping")
    missing = [
        key
        for key in ("config", "spec", "feature_names", "normalizer", "state_dict")
        if key not in payload
    ]
    if missing:
        raise TickerMLError(f"{path}: checkpoint is missing field(s) {missing}")
    try:
        config = dict(payload["config"])
        spec = WindowSpec.from_dict(dict(payload["spec"]))
        feature_names = tuple(str(name) for name in payload["feature_names"])
        normalizer = Normalizer.from_dict(dict(payload["normalizer"]))
        if feature_names != tuple(spec.features):
            raise TickerMLError(f"{path}: checkpoint feature names do not match its spec")
        if len(normalizer.feature_mean) != len(feature_names):
            raise TickerMLError(f"{path}: normalizer shape does not match checkpoint features")
        model = build_model(
            str(config["model"]),
            window=spec.window,
            features=len(feature_names),
            hidden=int(config.get("hidden", 64)),
            filters=int(config.get("filters", 32)),
            kernel=int(config.get("kernel", 7)),
        )
    except TickerMLError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise TickerMLError(f"{path}: malformed checkpoint ({exc})") from exc
    try:
        model.load_state_dict(payload["state_dict"])
    except (RuntimeError, TypeError, ValueError) as exc:
        raise TickerMLError(f"{path}: incompatible checkpoint weights ({exc})") from exc
    model.eval()
    return Checkpoint(
        model=model,
        config=config,
        spec=spec,
        feature_names=feature_names,
        normalizer=normalizer,
    )


@torch.no_grad()
def predict_split(
    checkpoint: Checkpoint,
    split: Split,
    *,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Return a frame of ``timestamp, actual, predicted, naive, residual``."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    X = torch.as_tensor(checkpoint.normalizer.transform_X(split.X), dtype=torch.float32)
    outputs: list[np.ndarray] = []
    for start in range(0, X.shape[0], batch_size):
        batch = X[start : start + batch_size]
        outputs.append(checkpoint.model(batch).detach().cpu().numpy())
    scaled = np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float64)
    predictions = checkpoint.normalizer.inverse_y(scaled)
    if predictions.shape != split.y.shape:
        raise TickerMLError("checkpoint produced a different number of predictions than the split")
    frame = pd.DataFrame(
        {
            "actual": split.y,
            "predicted": predictions,
            "naive": split.last_observed,
            "residual": split.y - predictions,
        },
        index=split.timestamps,
    )
    frame.index.name = "timestamp"
    return frame


def predict(data: WindowedData, run_dir: str | Path, *, split: str = "test") -> pd.DataFrame:
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val', or 'test'")
    checkpoint = load_checkpoint(run_dir)
    return predict_split(checkpoint, getattr(data, split))
