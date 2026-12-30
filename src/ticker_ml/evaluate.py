"""Reload a saved run and predict a split."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .data.scale import Normalizer
from .data.targets import predictions_to_price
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
        if not isinstance(payload, dict):
            raise ValueError("checkpoint payload is not a mapping")
        config = dict(payload["config"])
        spec = WindowSpec.from_dict(dict(payload["spec"]))
        feature_names = tuple(str(name) for name in payload["feature_names"])
        normalizer = Normalizer.from_dict(dict(payload["normalizer"]))
        model = build_model(
            str(config["model"]),
            window=spec.window,
            features=len(feature_names),
            hidden=int(config.get("hidden", 64)),
            filters=int(config.get("filters", 32)),
            kernel=int(config.get("kernel", 7)),
            dropout=float(config.get("dropout", 0.0)),
        )
        model.load_state_dict(payload["state_dict"])
    except (
        OSError,
        EOFError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        pickle.UnpicklingError,
    ) as exc:
        raise TickerMLError(f"{path}: invalid checkpoint ({exc})") from exc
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
    if split.X.shape[-1] != len(checkpoint.feature_names):
        raise TickerMLError(
            f"checkpoint expects {len(checkpoint.feature_names)} feature(s); "
            f"split has {split.X.shape[-1]}"
        )
    X = torch.as_tensor(checkpoint.normalizer.transform_X(split.X), dtype=torch.float32)
    outputs: list[np.ndarray] = []
    for start in range(0, X.shape[0], batch_size):
        batch = X[start : start + batch_size]
        outputs.append(checkpoint.model(batch).detach().cpu().numpy())
    scaled = np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float64)
    predictions = predictions_to_price(
        scaled,
        split.last_observed,
        checkpoint.normalizer,
        checkpoint.spec.target_mode,
    )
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
