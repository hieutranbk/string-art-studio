"""Post effects on the final frame (layer 12): vignette, warmth, film grain. Spec: docs/04 §2, §9.

All effects work in place on uint8 RGBA in one parallel numba pass. Grain comes from a small bank
of pre-generated noise tiles picked per frame from a seeded generator (deterministic videos).
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit, prange

from stringart.config import PostConfig

GRAIN_TILES = 6
GRAIN_STD_PER_UNIT = 0.35 * 255  # grain = 0.03 -> ~2.7 levels std
WARMTH_GAINS = (0.6, 0.15, -0.6)  # per unit of warmth: R up, G slightly up, B down
VIGNETTE_START = 0.35  # normalized radius where darkening starts


@njit(cache=True, parallel=True)
def _post_kernel(
    frame: np.ndarray, vignette: np.ndarray, gains: np.ndarray, grain: np.ndarray, use_grain: bool
) -> None:
    h, w = frame.shape[0], frame.shape[1]
    for y in prange(h):
        for x in range(w):
            v = vignette[y, x]
            g = grain[y, x] if use_grain else np.float32(0.0)
            for c in range(3):
                val = np.float32(frame[y, x, c]) * v * gains[c] + g
                if val < 0.0:
                    val = np.float32(0.0)
                elif val > 255.0:
                    val = np.float32(255.0)
                frame[y, x, c] = np.uint8(val + np.float32(0.5))


def vignette_mask(width: int, height: int, strength: float) -> np.ndarray:
    """Multiplicative darkening (H, W) float32: 1 inside, down to 1 - strength in the corners."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    r = np.hypot((xx - (width - 1) / 2) / ((width - 1) / 2), (yy - (height - 1) / 2) / ((height - 1) / 2))
    r /= np.sqrt(2.0)
    t = np.clip((r - VIGNETTE_START) / (1.0 - VIGNETTE_START), 0.0, 1.0)
    return (1.0 - strength * t * t * (3 - 2 * t)).astype(np.float32)


class PostFx:
    """Vignette + warmth + grain for one output size."""

    def __init__(self, cfg: PostConfig, width: int, height: int, seed: int = 0) -> None:
        self.cfg = cfg
        self.vignette = (
            vignette_mask(width, height, cfg.vignette)
            if cfg.vignette > 0
            else np.ones((height, width), np.float32)
        )
        self.gains = np.array([1.0 + cfg.warmth * g for g in WARMTH_GAINS], dtype=np.float32)
        if cfg.grain > 0:
            bank_rng = np.random.default_rng(seed + 1)
            std = cfg.grain * GRAIN_STD_PER_UNIT
            self._tiles = [
                (
                    cv2.GaussianBlur(
                        bank_rng.standard_normal((height, width)).astype(np.float32), (0, 0), 0.6
                    )
                    * std
                    * 1.6
                )
                for _ in range(GRAIN_TILES)
            ]
        else:
            self._tiles = [np.zeros((1, 1), np.float32)]

    @property
    def enabled(self) -> bool:
        """False when every effect is off."""
        c = self.cfg
        return c.vignette > 0 or c.grain > 0 or c.warmth != 0

    def apply(self, frame: np.ndarray, frame_index: int) -> np.ndarray:
        """Apply in place to a uint8 RGBA/RGB frame; grain tile and offset depend only on frame_index."""
        if not self.enabled:
            return frame
        use_grain = self.cfg.grain > 0
        grain = self._tiles[0]
        if use_grain:
            rng = np.random.default_rng((frame_index * 7919) & 0x7FFFFFFF)
            tile = self._tiles[int(rng.integers(len(self._tiles)))]
            sy, sx = int(rng.integers(tile.shape[0])), int(rng.integers(tile.shape[1]))
            grain = np.roll(tile, (sy, sx), axis=(0, 1))
        _post_kernel(frame, self.vignette, self.gains, grain, use_grain)
        return frame
