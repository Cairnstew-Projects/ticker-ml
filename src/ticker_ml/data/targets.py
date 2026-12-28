"""Target framing: absolute level, delta, or log ratio from the last bar.

The persistence baseline predicts "next value equals the last observed value".
Training directly on the level forces the model to reconstruct a drifting price
from training statistics; training on the delta from ``last_observed`` makes
the naive forecast the zero target, so a model that learns nothing scores zero
skill instead of inheriting a level-shift penalty. The log framing is the
multiplicative analogue: the model predicts ``log(y / last_observed)`` and the
prediction is reconstructed as ``last_observed * exp(output)``. It requires
strictly positive targets/anchors and is suited to returns and positive
volatility series.

Both functions here are pure and shared by training and evaluation so the
checkpoint's ``target_mode`` is interpreted in exactly one place.
"""

from __future__ import annotations

import numpy as np

from .scale import Normalizer
from .windows import TARGET_MODES, Split


def _anchor(last_observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
    anchor = np.asarray(last_observed, dtype=np.float64).reshape(-1)
    if anchor.shape != expected.shape:
        raise ValueError(
            f"shape mismatch: last_observed {anchor.shape} vs predictions {expected.shape}"
        )
    return anchor


def target_values(split: Split, mode: str) -> np.ndarray:
    """Return the training target for *split* in the requested framing."""
    targets = np.asarray(split.y, dtype=np.float64).reshape(-1)
    if mode == "level":
        return targets
    if mode == "delta":
        anchor = _anchor(split.last_observed, targets)
        return targets - anchor
    if mode == "log":
        anchor = _anchor(split.last_observed, targets)
        if not np.all(targets > 0.0) or not np.all(anchor > 0.0):
            raise ValueError(
                "target_mode='log' requires strictly positive target and last_observed values"
            )
        return np.log(targets / anchor)
    raise ValueError(f"target_mode must be one of {TARGET_MODES}; got {mode!r}")


def predictions_to_price(
    predictions_scaled: np.ndarray,
    last_observed: np.ndarray,
    normalizer: Normalizer,
    mode: str,
) -> np.ndarray:
    """Invert scaled model outputs back to target units for *mode*."""
    scaled = np.asarray(predictions_scaled, dtype=np.float64).reshape(-1)
    values = normalizer.inverse_y(scaled)
    if mode == "level":
        return values
    if mode == "delta":
        anchor = _anchor(last_observed, values)
        return anchor + values
    if mode == "log":
        anchor = _anchor(last_observed, values)
        if not np.all(anchor > 0.0):
            raise ValueError("target_mode='log' requires strictly positive last_observed values")
        return anchor * np.exp(values)
    raise ValueError(f"target_mode must be one of {TARGET_MODES}; got {mode!r}")
