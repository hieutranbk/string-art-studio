"""Shared darkness model B = prod(1 - min(alpha * coverage, 1)), used by BOTH generator and renderer.
Spec: docs/03 §3, docs/04 §3.1.

The model works on LINEAR light. Images are converted with `srgb_to_linear` on the way in
(preprocess) and `linear_to_srgb` on the way out (preview / export / renderer).
Canvas brightness B is a flat float64 array of length R*R (1 = bare board, 0 = fully covered).

Multicolor (task 5.12, docs/03 §3.2, docs/09 §C.2): colour-filter model per linear RGB channel,
T_ch = prod_j (1 - min(alpha * c_j, 1) * s_j,ch) with filter strength s_ch = 1 - thread_ch, and the
board seen through the threads is bg_ch * T_ch. A black thread (s = 1) gives T_ch == B bit for bit,
so the monochrome model is the special case. The model can only darken the board, hence light
board faces only (`check_light_background`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numba import njit

from stringart.geometry.lines import chord, raster_ends, wu_line


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    """sRGB-encoded values in [0, 1] -> linear light in [0, 1] (IEC 61966-2-1)."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    """Linear light in [0, 1] -> sRGB-encoded values in [0, 1]."""
    v = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1.0 / 2.4) - 0.055).astype(np.float32)


def hex_to_linear_rgb(color: str) -> np.ndarray:
    """'#rrggbb' -> linear RGB float32 (3,)."""
    s = color.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"expected '#rrggbb', got {color!r}")
    srgb = np.array([int(s[k : k + 2], 16) for k in (0, 2, 4)], dtype=np.float32) / 255.0
    return srgb_to_linear(srgb)


def compose_rgb(brightness: np.ndarray, thread_color: str, background: str) -> np.ndarray:
    """Colorize canvas brightness: lin = bg * B + thread * (1 - B), then sRGB-encode -> uint8 (H, W, 3).

    Equivalent to alpha-blending the thread color over the board with the same coverage model.
    """
    b = np.asarray(brightness, dtype=np.float32)[..., None]
    lin = hex_to_linear_rgb(background) * b + hex_to_linear_rgb(thread_color) * (1.0 - b)
    return np.clip(np.rint(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)


@njit(cache=True)
def thread_cover(alpha: float, c: float) -> float:
    """Fraction of a pixel covered by one thread: a = min(alpha * c, 1) (docs/03 §3)."""
    a = alpha * c
    return a if a < 1.0 else 1.0


@njit(cache=True)
def apply_coverage(brightness: np.ndarray, idx: np.ndarray, cov: np.ndarray, n: int, alpha: float) -> None:
    """In place: B[x] *= 1 - min(alpha * c(x), 1) for the first n pixels of a rasterized line."""
    for t in range(n):
        brightness[idx[t]] *= 1.0 - thread_cover(alpha, cov[t])


@njit(cache=True)
def _render(pins_xy: np.ndarray, seq: np.ndarray, resolution: int, alpha: float) -> np.ndarray:
    b = np.ones(resolution * resolution, dtype=np.float64)
    m = 2 * (resolution + 2)  # == geometry.lines.max_line_pixels(resolution)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for k in range(seq.shape[0] - 1):
        n = chord(pins_xy, seq[k], seq[k + 1], resolution, idx, cov)
        apply_coverage(b, idx, cov, n, alpha)
    return b


@njit(cache=True)
def _render_ends(ends: np.ndarray, resolution: int, alpha: float) -> np.ndarray:
    b = np.ones(resolution * resolution, dtype=np.float64)
    m = 2 * (resolution + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for k in range(ends.shape[0]):
        n = wu_line(ends[k, 0], ends[k, 1], ends[k, 2], ends[k, 3], resolution, resolution, idx, cov)
        apply_coverage(b, idx, cov, n, alpha)
    return b


def render_brightness(
    pins_xy: np.ndarray,
    sequence: Sequence[int] | np.ndarray,
    resolution: int,
    alpha: float,
    pin_radius: float = 0.0,
) -> np.ndarray:
    """Linear canvas brightness (R, R) float64 after stringing a 0-based pin sequence.

    `pin_radius` > 0: each line touches the nail flanks (`geometry.lines.tangent_endpoints`, docs/03
    §3.1) instead of the pin centres."""
    seq = np.asarray(sequence, dtype=np.int64)
    xy = np.ascontiguousarray(pins_xy, dtype=np.float64)
    if pin_radius > 0.0:
        b = _render_ends(raster_ends(xy, seq, float(pin_radius)), int(resolution), float(alpha))
    else:
        b = _render(xy, seq, int(resolution), float(alpha))
    return b.reshape(resolution, resolution)


# ---------------------------------------------------------------- multicolor (colour filter)

MIN_FILTER_BACKGROUND_LUMINANCE = 0.5
"""Board faces darker than this (relative luminance, linear) are refused by the filter model."""

ThreadSpec = str | np.ndarray


def relative_luminance(color: str) -> float:
    """Relative luminance Y (Rec. 709 weights on linear RGB) of '#rrggbb', in [0, 1]."""
    r, g, b = hex_to_linear_rgb(color).astype(np.float64)
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)


def check_light_background(background: str) -> None:
    """Raise ValueError when `background` is too dark for the colour-filter model (docs/09 §E.3)."""
    y = relative_luminance(background)
    if y < MIN_FILTER_BACKGROUND_LUMINANCE:
        raise ValueError(
            f"multicolor threads need a light board face: background {background} has relative "
            f"luminance {y:.2f} < {MIN_FILTER_BACKGROUND_LUMINANCE} (coloured threads can only darken "
            "the board, so light threads on a dark board cannot be shown); pick a lighter background"
        )


def filter_strength(color: str) -> np.ndarray:
    """Per-channel filter strength s = 1 - linear thread colour, float64 (3,); black -> (1, 1, 1)."""
    return 1.0 - hex_to_linear_rgb(color).astype(np.float64)


@njit(cache=True)
def apply_filter_coverage(
    trans: np.ndarray, idx: np.ndarray, cov: np.ndarray, n: int, alpha: float, strength: np.ndarray
) -> None:
    """In place on trans (3, R*R): T_ch[x] *= 1 - min(alpha * c(x), 1) * s_ch."""
    for t in range(n):
        a = thread_cover(alpha, cov[t])
        p = idx[t]
        for ch in range(3):
            trans[ch, p] *= 1.0 - a * strength[ch]


@njit(cache=True)
def _render_filter(
    trans: np.ndarray, ends: np.ndarray, resolution: int, alpha: float, strength: np.ndarray
) -> None:
    m = 2 * (resolution + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for k in range(ends.shape[0]):
        n = wu_line(ends[k, 0], ends[k, 1], ends[k, 2], ends[k, 3], resolution, resolution, idx, cov)
        apply_filter_coverage(trans, idx, cov, n, alpha, strength)


def render_transmission(
    pins_xy: np.ndarray,
    threads: Sequence[tuple[Sequence[int] | np.ndarray, ThreadSpec]],
    resolution: int,
    alpha: float,
    pin_radius: float = 0.0,
) -> np.ndarray:
    """Per-channel transmission T (3, R, R) float64 of several threads, each (0-based pin path,
    '#rrggbb' colour or filter strength (3,)). Lines are rasterized like `render_brightness`
    (`raster_ends`), so a single black thread reproduces it bit for bit in every channel."""
    xy = np.ascontiguousarray(pins_xy, dtype=np.float64)
    trans = np.ones((3, resolution * resolution), dtype=np.float64)
    for seq, spec in threads:
        strength = filter_strength(spec) if isinstance(spec, str) else np.asarray(spec, dtype=np.float64)
        if strength.shape != (3,):
            raise ValueError(f"filter strength must have shape (3,), got {strength.shape}")
        ends = raster_ends(xy, np.asarray(seq, dtype=np.int64), float(pin_radius))
        _render_filter(trans, ends, int(resolution), float(alpha), np.ascontiguousarray(strength))
    return trans.reshape(3, resolution, resolution)


def compose_filter_rgb(transmission: np.ndarray, background: str) -> np.ndarray:
    """Board seen through coloured threads: lin_ch = bg_ch * T_ch, sRGB-encoded -> uint8 (H, W, 3).
    With one black thread this equals `compose_rgb(B, "#000000", background)` bit for bit."""
    t = np.moveaxis(np.asarray(transmission, dtype=np.float32), 0, -1)
    lin = hex_to_linear_rgb(background) * t
    return np.clip(np.rint(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)
