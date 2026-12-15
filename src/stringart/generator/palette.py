"""Thread palettes for multicolor string art (task 5.13). Spec: docs/03 §3.3, docs/09 §C.2.

- Manual: named threads from `THREAD_COLORS` (a short DMC-like list) or '#rrggbb'.
- Automatic (`auto_palette`), on the subject only (target importance: a removed / light background
  weighs ~0 and never pulls the palette):
  1. histogram: every subject pixel votes, weighted by importance and darkness, for the thread that
     best explains its colour in the colour-filter model (transmission on the segment 1 -> c);
  2. black + every (k - 1)-subset of the top candidates: Floyd-Steinberg dithering of the target
     into {board, threads}, scored by importance-weighted mean CIEDE2000 between the blurred
     dither and the target (seen colours bg * T); the lowest error wins.

Dithering works on linear transmission (threads average light linearly); colours are compared in
CIELAB. Deterministic (no randomness).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numba import njit
from skimage.color import deltaE_ciede2000, rgb2lab

from stringart.generator.darkness import hex_to_linear_rgb, linear_to_srgb
from stringart.generator.preprocess import Target, filter_target

if TYPE_CHECKING:
    from stringart.config import GeneratorConfig

THREAD_COLORS: dict[str, str] = {
    "black": "#000000",
    "charcoal": "#3b3b3b",
    "grey": "#7a7a7a",
    "dark_brown": "#4a2c1a",
    "brown": "#7b4a2a",
    "tan": "#c08a5a",
    "skin": "#e8b48f",
    "dark_red": "#7a1020",
    "red": "#c8102e",
    "coral": "#f0645a",
    "orange": "#f07f12",
    "gold": "#d4a017",
    "yellow": "#f5d000",
    "olive": "#6b6b1e",
    "green": "#2e8b3a",
    "dark_green": "#174d2a",
    "teal": "#1f7a7a",
    "sky_blue": "#5aa7e0",
    "blue": "#1f4fbf",
    "navy": "#1d2433",
    "purple": "#5b2a86",
    "magenta": "#b0306e",
    "pink": "#f08cb4",
    "lavender": "#a891d0",
}
"""Named thread colours (approximate DMC-like shades). No white: the light board face is the white."""

DEFAULT_K = 4
DEFAULT_CANDIDATES = 8
DITHER_SIZE = 192
"""Working side (px) of the automatic search."""
VIEW_SIGMA = 1.5
"""Blur (px at DITHER_SIZE) before comparing a dither with the target: what the eye averages."""


@dataclass(frozen=True)
class Palette:
    """Thread colours, darkest-first is not implied; `names[i]` labels `colors[i]` ('#rrggbb')."""

    names: tuple[str, ...]
    colors: tuple[str, ...]
    error: float | None = None  # mean weighted CIEDE2000 of the dither (auto palettes)

    def __len__(self) -> int:
        return len(self.colors)


def _hex(color: str) -> str:
    s = color.strip().lower()
    if len(s) != 7 or s[0] != "#" or any(ch not in "0123456789abcdef" for ch in s[1:]):
        raise ValueError(f"expected '#rrggbb', got {color!r}")
    return s


def manual_palette(items: Sequence[str]) -> Palette:
    """Palette from thread names (`THREAD_COLORS`, case-insensitive, '-'/' ' as '_') or '#rrggbb'."""
    if not items:
        raise ValueError("a palette needs at least one thread colour")
    names, colors = [], []
    for raw in items:
        item = raw.strip()
        if item.startswith("#"):
            c = _hex(item)
            name = next((n for n, h in THREAD_COLORS.items() if h == c), c)
        else:
            name = item.lower().replace("-", "_").replace(" ", "_")
            if name not in THREAD_COLORS:
                raise ValueError(f"unknown thread colour {raw!r}; known: {', '.join(THREAD_COLORS)}")
            c = THREAD_COLORS[name]
        if c in colors:
            raise ValueError(f"thread colour {raw!r} appears twice in the palette")
        names.append(name)
        colors.append(c)
    return Palette(tuple(names), tuple(colors))


# ---------------------------------------------------------------- dithering


@njit(cache=True)
def dither_fs(img: np.ndarray, inks: np.ndarray) -> np.ndarray:
    """Floyd-Steinberg: (H, W, 3) float64 -> ink index (H, W) int64, inks (P, 3), nearest in L2."""
    h, w = img.shape[0], img.shape[1]
    buf = img.copy()
    out = np.empty((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            best, bd = 0, 1e300
            for k in range(inks.shape[0]):
                d = 0.0
                for ch in range(3):
                    e = buf[y, x, ch] - inks[k, ch]
                    d += e * e
                if d < bd:
                    best, bd = k, d
            out[y, x] = best
            for ch in range(3):
                err = buf[y, x, ch] - inks[best, ch]
                if x + 1 < w:
                    buf[y, x + 1, ch] += err * 7.0 / 16.0
                if y + 1 < h:
                    if x > 0:
                        buf[y + 1, x - 1, ch] += err * 3.0 / 16.0
                    buf[y + 1, x, ch] += err * 5.0 / 16.0
                    if x + 1 < w:
                        buf[y + 1, x + 1, ch] += err * 1.0 / 16.0
    return out


def _inks(colors: Sequence[str]) -> np.ndarray:
    """Board (transmission 1) followed by each thread at full coverage (transmission = its colour)."""
    rows = [np.ones(3)] + [hex_to_linear_rgb(c).astype(np.float64) for c in colors]
    return np.ascontiguousarray(np.stack(rows))


def _lab(trans: np.ndarray, bg_lin: np.ndarray) -> np.ndarray:
    """Seen colour bg * T (H, W, 3) -> CIELAB."""
    return rgb2lab(linear_to_srgb((trans * bg_lin).astype(np.float32)).astype(np.float64))


def _working(target: Target, background: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Target transmission (size, size, 3) float64 and subject weight (size, size) float64."""
    t = np.moveaxis(filter_target(target, background), 0, -1)
    t = cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    w = cv2.resize(target.importance.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(t), np.maximum(w.astype(np.float64), 0.0)


def dither_error(t: np.ndarray, w: np.ndarray, colors: Sequence[str], background: str) -> float:
    """Importance-weighted mean CIEDE2000 between the blurred dither of `t` into the palette and `t`."""
    inks = _inks(colors)
    d = inks[dither_fs(t, inks)]
    blur = (0, 0)
    seen = cv2.GaussianBlur(d, blur, VIEW_SIGMA)
    ref = cv2.GaussianBlur(t, blur, VIEW_SIGMA)
    bg = hex_to_linear_rgb(background).astype(np.float64)
    de = deltaE_ciede2000(_lab(ref, bg), _lab(seen, bg))
    ws = w.sum()
    return float((de * w).sum() / ws) if ws > 0 else float(de.mean())


# ---------------------------------------------------------------- automatic palette


def candidate_votes(t: np.ndarray, w: np.ndarray, colors: Sequence[str]) -> np.ndarray:
    """Weighted votes per colour: each pixel votes for the colour whose filter segment 1 -> c (all
    coverages of that thread) passes closest to its transmission; weight = importance * darkness."""
    x = (1.0 - t).reshape(-1, 3)  # absorbed part
    s = np.stack([1.0 - hex_to_linear_rgb(c).astype(np.float64) for c in colors])  # (K, 3)
    a = np.clip(x @ s.T / np.maximum((s * s).sum(1), 1e-12), 0.0, 1.0)  # coverage on each segment
    res = ((x[:, None, :] - a[..., None] * s[None]) ** 2).sum(-1)  # (P, K)
    best = res.argmin(1)
    weight = w.ravel() * x.mean(1)  # bright pixels need no thread and tell little
    return np.bincount(best, weight, minlength=len(colors))


def auto_palette(
    target: Target,
    background: str,
    k: int = DEFAULT_K,
    candidates: int = DEFAULT_CANDIDATES,
    size: int = DITHER_SIZE,
    dictionary: dict[str, str] | None = None,
) -> Palette:
    """Best k-thread palette (always with black) for the subject of `target` (needs `target.color`)."""
    dictionary = THREAD_COLORS if dictionary is None else dictionary
    if "black" not in dictionary:
        raise ValueError("the thread dictionary must contain 'black'")
    if not 1 <= k <= len(dictionary):
        raise ValueError(f"k must be in 1..{len(dictionary)}, got {k}")
    names = list(dictionary)
    t, w = _working(target, background, size)
    votes = candidate_votes(t, w, [dictionary[n] for n in names])
    order = [i for i in np.argsort(-votes, kind="stable") if names[i] != "black"]
    pool = [names[i] for i in order[: max(candidates, k - 1)]]
    best: Palette | None = None
    for combo in itertools.combinations(pool, k - 1):
        chosen = ("black", *combo)
        err = dither_error(t, w, [dictionary[n] for n in chosen], background)
        if best is None or err < best.error - 1e-12:
            best = Palette(chosen, tuple(dictionary[n] for n in chosen), err)
    assert best is not None
    return best


def palette_for_image(
    image: Path,
    cfg: GeneratorConfig,
    crop: tuple[int, int, int] | None = None,
    k: int = DEFAULT_K,
) -> tuple[Palette, Target]:
    """Automatic palette of an image file as `generate` would preprocess it (crop, alpha cutout),
    with the colour target (shared by `generate --colors auto`, the UI and the palette preview)."""
    from stringart.generator.darkness import check_light_background
    from stringart.generator.preprocess import load_alpha, preprocess

    check_light_background(cfg.thread.background)
    target = preprocess(Path(image), cfg, crop, load_alpha(Path(image)), with_color=True)
    return auto_palette(target, cfg.thread.background, k=k), target


def dither_preview(target: Target, palette: Palette, background: str, size: int | None = None) -> np.ndarray:
    """uint8 RGB (S, S, 3): the target dithered into {board, palette threads}, as seen on the board."""
    size = target.resolution if size is None else size
    t = np.moveaxis(filter_target(target, background), 0, -1).astype(np.float64)
    if size != target.resolution:
        t = cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    inks = _inks(palette.colors)
    seen = inks[dither_fs(np.ascontiguousarray(t), inks)] * hex_to_linear_rgb(background).astype(np.float64)
    return np.clip(np.rint(linear_to_srgb(seen.astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)


def target_preview_rgb(target: Target, background: str) -> np.ndarray:
    """uint8 RGB of the colour target as seen on the board (bg * T)."""
    t = np.moveaxis(filter_target(target, background), 0, -1)
    seen = t * hex_to_linear_rgb(background)
    return np.clip(np.rint(linear_to_srgb(seen.astype(np.float32)) * 255.0), 0, 255).astype(np.uint8)


def swatches(palette: Palette, width: int, height: int = 48) -> np.ndarray:
    """uint8 RGB strip with one block per thread colour."""
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    edges = np.linspace(0, width, len(palette) + 1).astype(int)
    for c, x0, x1 in zip(palette.colors, edges[:-1], edges[1:], strict=True):
        strip[:, x0:x1] = [int(c[i : i + 2], 16) for i in (1, 3, 5)]
    return strip


__all__ = [
    "DEFAULT_K",
    "THREAD_COLORS",
    "Palette",
    "auto_palette",
    "candidate_votes",
    "dither_error",
    "dither_fs",
    "dither_preview",
    "manual_palette",
    "palette_for_image",
    "swatches",
    "target_preview_rgb",
]
