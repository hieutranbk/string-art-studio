"""Shared darkness model B = prod(1 - min(alpha * coverage, 1)), used by BOTH generator and renderer.
Spec: docs/03 §3, docs/04 §3.1.

The model works on LINEAR light. Images are converted with `srgb_to_linear` on the way in
(preprocess) and `linear_to_srgb` on the way out (preview / export / renderer).

TODO (task 1.5): canvas accumulation helpers for the multiplicative model.
"""

from __future__ import annotations

import numpy as np


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    """sRGB-encoded values in [0, 1] -> linear light in [0, 1] (IEC 61966-2-1)."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    """Linear light in [0, 1] -> sRGB-encoded values in [0, 1]."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1.0 / 2.4) - 0.055).astype(np.float32)
