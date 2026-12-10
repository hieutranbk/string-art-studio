"""Accumulated thread layer, alpha_render = alpha * P / R_alg. Spec: docs/04 §3. Roadmap task 2.3.

The thread layer uses the generator's own rasterizer and darkness model (geometry.lines.chord +
generator.darkness, CLAUDE.md "one darkness model") instead of skia strokes, so the last frame
reproduces `export.render_preview` pixel for pixel:

- the S x S thread box and the pins come from `scene_geometry(..., resolution=R)` (preview-aligned);
- alpha_render = opacity * S / R (docs/04 §3.1; S is the preview-equivalent size, P = S - 2S/R);
- color: lin = face_lin * B + thread_lin * (1 - B), then sRGB-encoded (same as darkness.compose_rgb,
  with the board face pixels of the scene as background).

Lines are append-only: `commit_to(k)` strings lines up to k; brightness is updated incrementally in
the same multiplication order as darkness.render_brightness (bitwise identical result).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from numba import njit, prange

from stringart.config import PinNumbering
from stringart.generator.darkness import apply_coverage, hex_to_linear_rgb, linear_to_srgb, srgb_to_linear
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.lines import chord
from stringart.geometry.pins import pin_positions_for_image
from stringart.render.scene import StaticLayers

LUT_BITS = 16
_LUT_MAX = (1 << LUT_BITS) - 1
_SRGB_LUT = np.clip(
    np.rint(linear_to_srgb(np.arange(_LUT_MAX + 1, dtype=np.float32) / _LUT_MAX) * 255.0), 0, 255
).astype(np.uint8)
"""Linear [0, 1] quantized to 16 bits -> sRGB uint8 (error <= 1 level vs. exact encoding)."""


def encode_srgb_u8(linear: np.ndarray) -> np.ndarray:
    """Fast linear -> sRGB uint8 through a 16-bit lookup table."""
    idx = np.clip(linear, 0.0, 1.0) * np.float32(_LUT_MAX) + np.float32(0.5)
    return _SRGB_LUT[idx.astype(np.uint16)]


@njit(cache=True)
def _apply_range(
    brightness: np.ndarray,
    pins_xy: np.ndarray,
    seq: np.ndarray,
    start: int,
    end: int,
    size: int,
    alpha: float,
) -> None:
    """Multiply chords seq[k] -> seq[k+1] for k in [start, end) into the flat brightness buffer."""
    m = 2 * (size + 2)  # == geometry.lines.max_line_pixels(size)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for k in range(start, end):
        n = chord(pins_xy, seq[k], seq[k + 1], size, idx, cov)
        apply_coverage(brightness, idx, cov, n, alpha)


@njit(cache=True, parallel=True)
def _compose_box(
    dst: np.ndarray,
    brightness: np.ndarray,
    face_lin: np.ndarray,
    face_u8: np.ndarray,
    thread_lin: np.ndarray,
    lut: np.ndarray,
) -> None:
    """dst[y, x] = sRGB(face_lin * B + thread_lin * (1 - B)); untouched pixels (B >= 1) copy face_u8."""
    size = dst.shape[0]
    scale = np.float32(lut.shape[0] - 1)
    for y in prange(size):
        for x in range(size):
            b = brightness[y * size + x]
            if b >= 1.0:
                for c in range(3):
                    dst[y, x, c] = face_u8[y, x, c]
            else:
                bf = np.float32(b)
                for c in range(3):
                    v = face_lin[y, x, c] * bf + thread_lin[c] * (np.float32(1.0) - bf)
                    if v < 0.0:
                        v = np.float32(0.0)
                    elif v > 1.0:
                        v = np.float32(1.0)
                    dst[y, x, c] = lut[int(v * scale + np.float32(0.5))]


class ThreadCanvas:
    """Layer 5 (accumulated threads) composited between the static `below` and `pins` layers."""

    def __init__(
        self,
        layers: StaticLayers,
        sequence: Sequence[int] | np.ndarray,
        num_pins: int,
        numbering: PinNumbering,
        opacity: float,
        resolution: int,
        thread_color: str,
    ) -> None:
        geo = layers.geometry
        if geo.thread_box is None or geo.resolution != resolution:
            raise ValueError(
                "static layers must be built with the generator resolution (scene_geometry(..., R))"
            )
        self.layers = layers
        self.x0, self.y0, self.size = geo.thread_box
        scale = self.size / resolution
        self.alpha = float(opacity) * scale
        if self.alpha > 1.0:
            warnings.warn(
                f"alpha_render = {self.alpha:.2f} > 1: thread wider than a pixel is clamped "
                "(lower line_weight or the board size)",
                stacklevel=2,
            )
        # same expressions as export.render_preview -> identical pin coordinates
        self.pins_local = np.ascontiguousarray(
            pin_positions_for_image(num_pins, self.size, numbering, margin=PIN_MARGIN_PX * scale),
            dtype=np.float64,
        )
        self.sequence = np.ascontiguousarray(np.asarray(sequence, dtype=np.int64))
        if self.sequence.size and (self.sequence.min() < 0 or self.sequence.max() >= num_pins):
            raise ValueError("sequence must hold 0-based pin indices < num_pins")
        self.brightness = np.ones(self.size * self.size, dtype=np.float64)
        self.committed = 0

        box = (slice(self.y0, self.y0 + self.size), slice(self.x0, self.x0 + self.size))
        self._box = box
        self._face_u8 = np.ascontiguousarray(layers.below[box][..., :3])
        self._face_lin = srgb_to_linear(self._face_u8.astype(np.float32) / 255.0)
        self._thread_lin = hex_to_linear_rgb(thread_color).astype(np.float32)
        ys, xs = np.nonzero(layers.pins[..., 3])
        self._pin_px = (ys, xs)
        self._pin_src = layers.pins[ys, xs].astype(np.float32)

    @property
    def num_lines(self) -> int:
        """Total lines in the sequence."""
        return max(len(self.sequence) - 1, 0)

    def commit_to(self, k: int) -> None:
        """String lines [committed, k) (k is clamped to num_lines). Lines can only be added."""
        k = min(max(int(k), 0), self.num_lines)
        if k < self.committed:
            raise ValueError(f"cannot un-commit lines ({k} < {self.committed}); the layer is append-only")
        if k > self.committed:
            _apply_range(
                self.brightness, self.pins_local, self.sequence, self.committed, k, self.size, self.alpha
            )
            self.committed = k

    def thread_rgb(self) -> np.ndarray:
        """Board face with threads inside the S x S box, uint8 (S, S, 3)."""
        out = np.empty((self.size, self.size, 3), dtype=np.uint8)
        _compose_box(out, self.brightness, self._face_lin, self._face_u8, self._thread_lin, _SRGB_LUT)
        return out

    def compose(self, out: np.ndarray | None = None) -> np.ndarray:
        """Full frame RGBA: below + threads + pins (no hands / overlay). Reuses `out` if given."""
        if out is None:
            out = self.layers.below.copy()
        else:
            out[...] = self.layers.below
        _compose_box(
            out[self._box], self.brightness, self._face_lin, self._face_u8, self._thread_lin, _SRGB_LUT
        )
        ys, xs = self._pin_px
        a = self._pin_src[:, 3:4] / 255.0
        dst = out[ys, xs, :3].astype(np.float32)
        out[ys, xs, :3] = np.clip(np.rint(self._pin_src[:, :3] + dst * (1.0 - a)), 0, 255).astype(np.uint8)
        return out
