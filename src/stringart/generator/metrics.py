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


@dataclass(frozen=True)
class ColorMetrics:
    """Quality of a multicolor result (docs/03 §3.4), on the subject (importance-weighted)."""

    delta_e: float  # importance-weighted mean CIEDE2000 between blurred result and target
    ssim_l: float  # SSIM of L* inside the circle
    face_ssim_l: float | None = None  # SSIM of L* inside the face boxes


def viewed_lab(transmission: np.ndarray, background: str, sigma: float = BLUR_SIGMA_PX) -> np.ndarray:
    """Transmission (3, R, R) -> colour seen on the board (bg * T), sRGB-encoded, blurred, CIELAB."""
    from skimage.color import rgb2lab

    from stringart.generator.darkness import hex_to_linear_rgb

    lin = np.moveaxis(np.asarray(transmission, dtype=np.float32), 0, -1) * hex_to_linear_rgb(background)
    srgb = linear_to_srgb(lin)
    if sigma > 0:
        srgb = cv2.GaussianBlur(srgb, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    return rgb2lab(np.clip(srgb, 0.0, 1.0).astype(np.float64))


def compute_color_metrics(
    target: Target, transmission: np.ndarray, background: str, sigma: float = BLUR_SIGMA_PX
) -> ColorMetrics:
    """Weighted mean CIEDE2000 + SSIM on L* between the blurred result and the colour target
    (`preprocess.filter_target`); the removed / light background weighs ~0 like in the solver."""
    from skimage.color import deltaE_ciede2000

    from stringart.generator.preprocess import filter_target

    res = viewed_lab(transmission, background, sigma)
    tgt = viewed_lab(filter_target(target, background), background, sigma)
    w = target.importance.astype(np.float64)
    de = deltaE_ciede2000(tgt, res)
    wsum = w.sum()
    delta_e = float((de * w).sum() / wsum) if wsum > 0 else float(de[target.mask].mean())
    _, ssim_map = structural_similarity(
        tgt[..., 0] / 100.0, res[..., 0] / 100.0, data_range=1.0, full=True, gaussian_weights=True, sigma=1.5
    )
    ssim_l = float(ssim_map[target.mask].mean()) if target.mask.any() else 1.0
    face = face_region(target)
    face_ssim = float(ssim_map[face].mean()) if face.any() else None
    return ColorMetrics(delta_e=delta_e, ssim_l=ssim_l, face_ssim_l=face_ssim)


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
