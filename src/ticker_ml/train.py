"""Training loop, checkpointing, and run metadata."""

from __future__ import annotations

import hashlib
import math
import platform
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .baselines import score_baselines
from .data.scale import Normalizer
from .data.targets import predictions_to_price, target_values
from .data.windows import Split, WindowedData, WindowSpec
from .errors import TrainError
from .metrics import BaselineSkills, Metrics, evaluate
from .models import MODEL_NAMES, build_model, parameter_count
from .serialization import dumps_strict

LOSS_NAMES = ("huber", "mse", "mae")


def _criterion(name: str) -> nn.Module:
    if name == "huber":
        return nn.HuberLoss()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    raise ValueError(f"loss must be one of {LOSS_NAMES}; got {name!r}")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - CPU CI
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    model: str = "lstm"
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    patience: int = 5
    seed: int = 42
    hidden: int = 64
    filters: int = 32
    kernel: int = 7
    device: str = "cpu"
    weight_decay: float = 0.0
    dropout: float = 0.0
    grad_clip: float = 0.0
    loss: str = "huber"

    def __post_init__(self) -> None:
        if self.model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}; got {self.model!r}")
        if self.loss not in LOSS_NAMES:
            raise ValueError(f"loss must be one of {LOSS_NAMES}; got {self.loss!r}")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        numeric = (self.learning_rate, self.weight_decay, self.dropout, self.grad_clip)
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("learning_rate, weight_decay, dropout, and grad_clip must be finite")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if min(self.hidden, self.filters, self.kernel) < 1:
            raise ValueError("hidden, filters, and kernel must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.grad_clip < 0:
            raise ValueError("grad_clip must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        return cls(
            model=str(data.get("model", "lstm")),
            epochs=int(data.get("epochs", 30)),
            batch_size=int(data.get("batch_size", 64)),
            learning_rate=float(data.get("learning_rate", 1e-3)),
            patience=int(data.get("patience", 5)),
            seed=int(data.get("seed", 42)),
            hidden=int(data.get("hidden", 64)),
            filters=int(data.get("filters", 32)),
            kernel=int(data.get("kernel", 7)),
            device=str(data.get("device", "cpu")),
            weight_decay=float(data.get("weight_decay", 0.0)),
            dropout=float(data.get("dropout", 0.0)),
            grad_clip=float(data.get("grad_clip", 0.0)),
            loss=str(data.get("loss", "huber")),
        )


@dataclass(frozen=True, slots=True)
class RunResult:
    run_dir: Path
    config: TrainConfig
    spec: WindowSpec
    feature_names: tuple[str, ...]
    metrics: dict[str, Metrics]
    history: dict[str, list[float]]
    model_path: Path
    normalizer: Normalizer
    parameter_count: int
    baselines: BaselineSkills

    @property
    def test_metrics(self) -> Metrics:
        return self.metrics["test"]


def _to_tensors(split: Split, normalizer: Normalizer, spec: WindowSpec) -> TensorDataset:
    X = torch.as_tensor(normalizer.transform_X(split.X), dtype=torch.float32)
    y = torch.as_tensor(normalizer.transform_y(target_values(split, spec.target_mode)))
    return TensorDataset(X, y.to(dtype=torch.float32))


def _loader(
    dataset: TensorDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def _epoch_loss(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 0.0,
) -> float:
    total = 0.0
    count = 0
    training = optimizer is not None
    model.train(training)
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        predictions = model(features)
        loss = criterion(predictions, targets)
        if training:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += float(loss.detach()) * features.shape[0]
        count += int(features.shape[0])
    return total / max(count, 1)


@torch.no_grad()
def _predict_scaled(
    model: nn.Module,
    dataset: TensorDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    loader = _loader(dataset, batch_size=batch_size, shuffle=False)
    outputs: list[np.ndarray] = []
    for features, _ in loader:
        predictions = model(features.to(device))
        outputs.append(predictions.detach().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float64)


def _score(
    split: Split,
    predictions_scaled: np.ndarray,
    normalizer: Normalizer,
    spec: WindowSpec,
) -> Metrics:
    predictions = predictions_to_price(
        predictions_scaled,
        split.last_observed,
        normalizer,
        spec.target_mode,
    )
    return evaluate(split.y, predictions, split.last_observed)


def train(
    data: WindowedData,
    config: TrainConfig | None = None,
    out_dir: str | Path | None = None,
) -> RunResult:
    """Train one model on an already-windowed dataset and write the run.

    The scaler is fitted on the training split only, the validation split drives
    early stopping, and the test split is scored once with its predictions
    inversed back to price units.
    """
    config = config or TrainConfig()
    out = Path(out_dir) if out_dir is not None else Path("runs") / f"{config.model}-{config.seed}"
    out.mkdir(parents=True, exist_ok=True)

    _seed_everything(config.seed)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():  # pragma: no cover
        raise TrainError("device='cuda' requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():  # pragma: no cover
        raise TrainError("device='mps' requested but MPS is not available")

    normalizer = Normalizer.fit(
        data.train.X,
        target_values(data.train, data.spec.target_mode),
    )
    train_set = _to_tensors(data.train, normalizer, data.spec)
    val_set = _to_tensors(data.val, normalizer, data.spec)
    test_set = _to_tensors(data.test, normalizer, data.spec)

    train_loader = _loader(train_set, batch_size=config.batch_size, shuffle=True, seed=config.seed)
    val_loader = _loader(val_set, batch_size=config.batch_size, shuffle=False)

    model = build_model(
        config.model,
        window=data.spec.window,
        features=len(data.feature_names),
        hidden=config.hidden,
        filters=config.filters,
        kernel=config.kernel,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = _criterion(config.loss)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_epoch = 0
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        train_loss = _epoch_loss(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=config.grad_clip,
        )
        val_loss = _epoch_loss(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if config.patience and stale_epochs >= config.patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def score(split: Split, dataset: TensorDataset) -> Metrics:
        scaled = _predict_scaled(
            model,
            dataset,
            batch_size=config.batch_size,
            device=device,
        )
        return _score(split, scaled, normalizer, data.spec)

    metrics = {
        "train": score(data.train, train_set),
        "val": score(data.val, val_set),
        "test": score(data.test, test_set),
    }

    model_path = out / "model.pt"
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "config": config.to_dict(),
            "spec": data.spec.to_dict(),
            "feature_names": list(data.feature_names),
            "normalizer": normalizer.to_dict(),
            "parameter_count": parameter_count(model),
            "best_epoch": best_epoch,
        },
        model_path,
    )
    (out / "metrics.json").write_text(
        dumps_strict({name: metric.to_dict() for name, metric in metrics.items()}) + "\n"
    )
    (out / "history.json").write_text(dumps_strict(history) + "\n")
    ordered_input = data.frame.sort_index()
    index = pd.DatetimeIndex(ordered_input.index)
    coverage: dict[str, Any] = {}
    if "signals_missing" in ordered_input.columns:
        missing_flags = np.asarray(
            pd.to_numeric(ordered_input["signals_missing"], errors="coerce"),
            dtype=np.float64,
        )
        finite_flags = missing_flags[np.isfinite(missing_flags)]
        coverage["signals_missing"] = float(finite_flags.mean()) if finite_flags.size else None
    feature_coverage: dict[str, dict[str, int | float | None]] = {}
    for column in ordered_input.columns:
        values = np.asarray(
            pd.to_numeric(ordered_input[column], errors="coerce"),
            dtype=np.float64,
        )
        finite = int(np.isfinite(values).sum())
        missing = int(values.size - finite)
        feature_coverage[str(column)] = {
            "finite": finite,
            "missing": missing,
            "missing_rate": float(missing / values.size) if values.size else None,
        }
    coverage["features"] = feature_coverage
    baseline_skills = score_baselines(data.train, data.test)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "config": config.to_dict(),
        "spec": data.spec.to_dict(),
        "feature_names": list(data.feature_names),
        "input": {
            "rows": len(ordered_input),
            "start": index.min().isoformat() if len(index) else None,
            "end": index.max().isoformat() if len(index) else None,
            "sha256": hashlib.sha256(ordered_input.to_csv().encode("utf-8")).hexdigest(),
            "coverage": coverage,
            "prices_meta": data.prices_meta,
            "signals_meta": data.signals_meta,
        },
        "baselines": baseline_skills.to_dict(),
        "train/val/test_samples": [len(data.train), len(data.val), len(data.test)],
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "parameter_count": parameter_count(model),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (out / "run.json").write_text(dumps_strict(manifest) + "\n")

    return RunResult(
        run_dir=out,
        config=config,
        spec=data.spec,
        feature_names=tuple(data.feature_names),
        metrics=metrics,
        history=history,
        model_path=model_path,
        normalizer=normalizer,
        parameter_count=parameter_count(model),
        baselines=baseline_skills,
    )
