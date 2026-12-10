"""Blurred weighted MSE, SSIM, thread length. Spec: docs/03 §6. Roadmap task 1.6.

Quality is measured on what a viewer sees from a distance: both the result and the target are
converted to sRGB-encoded brightness and blurred with a Gaussian (sigma ~1.25 px at R).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from stringart.generator.darkness import linear_to_srgb
from stringart.generator.preprocess import Target

BLUR_SIGMA_PX = 1.25


@dataclass(frozen=True)
class Metrics:
    """Quality numbers stored in `stats` of *.stringart.json."""

    mse: float
    ssim: float
    face_ssim: float | None = None  # mean SSIM inside detected face boxes


def viewed(brightness_linear: np.ndarray, sigma: float = BLUR_SIGMA_PX) -> np.ndarray:
    """Linear brightness (R, R) -> blurred sRGB-encoded brightness float32 in [0, 1]."""
    srgb = linear_to_srgb(np.asarray(brightness_linear, dtype=np.float32))
    if sigma <= 0:
        return srgb
    return cv2.GaussianBlur(srgb, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def compute_metrics(target: Target, brightness: np.ndarray, sigma: float = BLUR_SIGMA_PX) -> Metrics:
    """Importance-weighted MSE and in-circle mean SSIM between blurred result and target."""
    res = viewed(np.asarray(brightness).reshape(target.darkness.shape), sigma)
    tgt = viewed(1.0 - target.darkness, sigma)
    w = target.importance.astype(np.float64)
    wsum = w.sum()
    mse = float(np.sum(w * (res - tgt) ** 2) / wsum) if wsum > 0 else 0.0
    _, ssim_map = structural_similarity(tgt, res, data_range=1.0, full=True, gaussian_weights=True, sigma=1.5)
    ssim = float(ssim_map[target.mask].mean()) if target.mask.any() else 1.0
    face = face_region(target)
    face_ssim = float(ssim_map[face].mean()) if face.any() else None
    return Metrics(mse=mse, ssim=ssim, face_ssim=face_ssim)


def face_region(target: Target) -> np.ndarray:
    """Boolean union of the target's face boxes, restricted to the circle."""
    region = np.zeros(target.mask.shape, dtype=bool)
    for x, y, w, h in target.faces:
        region[max(y, 0) : y + h, max(x, 0) : x + w] = True
    return region & target.mask


def error_map(target: Target, brightness: np.ndarray, sigma: float = BLUR_SIGMA_PX) -> np.ndarray:
    """|blurred result - blurred target| in sRGB brightness, 0 outside the circle, float32 (R, R)."""
    res = viewed(np.asarray(brightness).reshape(target.darkness.shape), sigma)
    tgt = viewed(1.0 - target.darkness, sigma)
    return np.where(target.mask, np.abs(res - tgt), 0.0).astype(np.float32)


def thread_length_m(
    sequence: Sequence[int], num_pins: int, diameter_mm: float, pin_diameter_mm: float
) -> float:
    """Thread length (m): sum of chord lengths on the board + pi * d_pin / 2 wrap per line (docs/03 §7)."""
    seq = np.asarray(sequence, dtype=np.int64)
    if seq.size < 2:
        return 0.0
    k = np.abs(np.diff(seq)) % num_pins
    chords = diameter_mm * np.sin(np.pi * k / num_pins)
    wraps = (seq.size - 1) * math.pi * pin_diameter_mm / 2.0
    return float((chords.sum() + wraps) / 1000.0)
