"""Feature scaling fitted on the training split only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

EPSILON = 1e-8


@dataclass(frozen=True, slots=True)
class Normalizer:
    """Per-feature standardisation with a separately scaled target.

    Fitting on the training split only is the leakage guard: validation and
    test statistics must never influence the transform the model sees.
    """

    feature_mean: np.ndarray
    feature_std: np.ndarray
    target_mean: float
    target_std: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> Normalizer:
        values = np.asarray(X, dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64).reshape(-1)
        if values.ndim != 3:
            raise ValueError(f"X must be (samples, window, features); got {values.shape}")
        if targets.size != values.shape[0]:
            raise ValueError("X and y disagree on the number of samples")
        flat = values.reshape(-1, values.shape[-1])
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < EPSILON, 1.0, std)

        target_std = float(targets.std())
        return cls(
            feature_mean=mean,
            feature_std=std,
            target_mean=float(targets.mean()),
            target_std=target_std if target_std >= EPSILON else 1.0,
        )

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64)
        return ((values - self.feature_mean) / self.feature_std).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        targets = np.asarray(y, dtype=np.float64).reshape(-1)
        return ((targets - self.target_mean) / self.target_std).astype(np.float32)

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        scaled = np.asarray(y, dtype=np.float64).reshape(-1)
        return scaled * self.target_std + self.target_mean

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Normalizer:
        return cls(
            feature_mean=np.asarray(data["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(data["feature_std"], dtype=np.float64),
            target_mean=float(data["target_mean"]),
            target_std=float(data["target_std"]),
        )
