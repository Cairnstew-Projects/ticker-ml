"""Target framing: forecast the absolute level or the delta from the last bar.

The persistence baseline predicts "next value equals the last observed value".
Training directly on the level forces the model to reconstruct a drifting price
from training statistics; training on the delta from ``last_observed`` makes
the naive forecast the zero target, so a model that learns nothing scores zero
skill instead of inheriting a level-shift penalty.

Both functions here are pure and shared by training and evaluation so the
checkpoint's ``target_mode`` is interpreted in exactly one place.
"""

from __future__ import annotations

import numpy as np

from .scale import Normalizer
from .windows import TARGET_MODES, Split


def target_values(split: Split, mode: str) -> np.ndarray:
    """Return the training target for *split* in the requested framing."""
    targets = np.asarray(split.y, dtype=np.float64).reshape(-1)
    if mode == "level":
        return targets
    if mode == "delta":
        anchor = np.asarray(split.last_observed, dtype=np.float64).reshape(-1)
        return targets - anchor
    raise ValueError(f"target_mode must be one of {TARGET_MODES}; got {mode!r}")


def predictions_to_price(
    predictions_scaled: np.ndarray,
    last_observed: np.ndarray,
    normalizer: Normalizer,
    mode: str,
) -> np.ndarray:
    """Invert scaled model outputs back to price units for *mode*."""
    scaled = np.asarray(predictions_scaled, dtype=np.float64).reshape(-1)
    values = normalizer.inverse_y(scaled)
    if mode == "level":
        return values
    if mode == "delta":
        anchor = np.asarray(last_observed, dtype=np.float64).reshape(-1)
        if anchor.shape != values.shape:
            raise ValueError(
                f"shape mismatch: last_observed {anchor.shape} vs predictions {values.shape}"
            )
        return anchor + values
    raise ValueError(f"target_mode must be one of {TARGET_MODES}; got {mode!r}")
