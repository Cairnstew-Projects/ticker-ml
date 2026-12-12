"""Shared forecaster contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class Forecaster(nn.Module, ABC):
    """A model that maps ``(batch, window, features)`` to ``(batch,)``."""

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:  # pragma: no cover - interface
        """Return one next-step prediction per input window."""


def parameter_count(module: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def as_batch(x: Tensor) -> Tensor:
    """Validate the input shape once, at the model boundary."""
    if x.ndim != 3:
        raise ValueError(f"expected input (batch, window, features); got {tuple(x.shape)}")
    return x.to(dtype=torch.float32)
