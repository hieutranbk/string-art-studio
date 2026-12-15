"""Post effects on the final frame (layer 12): vignette, warmth, film grain; overlay (layer 11, drawn
after them). Spec: docs/04 §2, §8, §9.

All effects work in place on uint8 RGBA in one parallel numba pass. Grain comes from a small bank
of pre-generated noise tiles picked per frame from a seeded generator (deterministic videos).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import skia
from numba import njit, prange

from stringart.config import OverlayConfig, PostConfig
from stringart.render.scene import hex_rgb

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


# ============================================================================ overlay (layer 11, task 3.8)

OVERLAY_FONT_FAMILIES = ("Segoe UI", "Roboto", "Arial", "DejaVu Sans")  # Vietnamese diacritics
TITLE_FADE_S = 0.4
BACKDROP_PAD = (0.55, 0.3)  # backdrop padding, x text size (horizontal, vertical)
TITLE_Y = 0.07  # title baseline band, fraction of the frame height


def format_counter(fmt: str, step: int, total: int, pin_from: int, pin_to: int, sep: str = ".") -> str:
    """Counter text, e.g. 'Bước 1.234 / 4.000 · Đinh 87 → 143' (thousands separated by `sep`)."""

    def n(v: int) -> str:
        return f"{v:,}".replace(",", sep)

    return fmt.format(step=n(step), total=n(total), pin_from=pin_from, pin_to=pin_to)


def _overlay_typeface(font: Path | None, weight: int) -> skia.Typeface:
    if font is not None and Path(font).is_file():
        tf = skia.Typeface.MakeFromFile(str(font))
        if tf is not None:
            return tf
    style = skia.FontStyle(weight, skia.FontStyle.kNormal_Width, skia.FontStyle.kUpright_Slant)
    for fam in OVERLAY_FONT_FAMILIES:
        tf = skia.Typeface(fam, style)
        if tf is not None and tf.getFamilyName() == fam:
            return tf
    return skia.Typeface("", style)


@lru_cache(maxsize=256)
def text_sprite(
    text: str,
    size: float,
    color: str,
    font: str | None,
    weight: int = 500,
    backdrop: str | None = None,
    backdrop_opacity: float = 0.0,
) -> np.ndarray:
    """Premultiplied uint8 RGBA image of `text` (skia, anti-aliased), optionally on a rounded backdrop."""
    tf = _overlay_typeface(Path(font) if font else None, weight)
    f = skia.Font(tf, size)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    m = f.getMetrics()
    tw = f.measureText(text)
    px, py = (BACKDROP_PAD[0] * size, BACKDROP_PAD[1] * size) if backdrop else (2.0, 2.0)
    w = max(1, int(np.ceil(tw + 2 * px)))
    h = max(1, int(np.ceil(m.fDescent - m.fAscent + 2 * py)))
    info = skia.ImageInfo.Make(w, h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    surf = skia.Surface.MakeRaster(info)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    if backdrop and backdrop_opacity > 0:
        r, g, b = (int(backdrop[i : i + 2], 16) for i in (1, 3, 5))
        paint = skia.Paint(AntiAlias=True, Color=skia.Color(r, g, b, int(round(255 * backdrop_opacity))))
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeWH(w, h), h / 2, h / 2), paint)
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    c.drawString(text, px, py - m.fAscent, f, skia.Paint(AntiAlias=True, Color=skia.Color(r, g, b, 255)))
    img = surf.makeImageSnapshot()
    arr = np.ascontiguousarray(
        img.toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    )
    arr.setflags(write=False)
    return arr


def blit_premul(frame: np.ndarray, sprite: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    """Composite a premultiplied RGBA sprite over an opaque RGBA frame at (x, y), clipped, in place."""
    h, w = sprite.shape[:2]
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if x0 >= x1 or y0 >= y1 or opacity <= 0:
        return
    s = sprite[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32) * float(min(opacity, 1.0))
    a = s[..., 3:4] / 255.0
    d = frame[y0:y1, x0:x1, :3].astype(np.float32)
    frame[y0:y1, x0:x1, :3] = np.clip(np.rint(s[..., :3] + d * (1.0 - a)), 0, 255).astype(np.uint8)


class Overlay:
    """Counter, progress bar, title, watermark on the final frame (docs/04 §8). Drawn after the post
    effects, in screen space: crisp text that neither follows the camera nor gets vignette/grain."""

    def __init__(
        self,
        cfg: OverlayConfig,
        width: int,
        height: int,
        labels: np.ndarray,
        pairs: np.ndarray | None = None,
        line_colors: list[str] | None = None,
    ) -> None:
        """`labels`: the sequence as displayed pin labels (1-based numbering of the board).
        Multicolor (task 5.16): `pairs` (K, 2) labels (from, to) of each line in stringing order
        (the path is not continuous across colour parts) and `line_colors` (K,) '#rrggbb': the
        counter then carries a swatch of the colour being strung."""
        self.cfg = cfg
        self.w, self.h = width, height
        if pairs is None:
            lab = np.asarray(labels)
            pairs = np.stack([lab[:-1], lab[1:]], axis=1) if len(lab) > 1 else np.zeros((0, 2), np.int64)
        self.pairs = np.asarray(pairs)
        self.total = len(self.pairs)
        self.line_colors = line_colors
        self.font = str(cfg.font) if cfg.font is not None else None

    @property
    def enabled(self) -> bool:
        """False when no element is switched on (frames are left untouched)."""
        c = self.cfg
        return c.counter or c.progress_bar or bool(c.title) or bool(c.watermark)

    def counter_text(self, committed: int) -> str:
        """Counter for `committed` strung lines; the pins are those of the line being strung."""
        k = min(max(committed, 0), max(self.total - 1, 0))
        a, b = (int(self.pairs[k, 0]), int(self.pairs[k, 1])) if self.total else (0, 0)
        c = self.cfg
        return format_counter(c.counter_format, min(committed, self.total), self.total, a, b, c.thousands_sep)

    def _place(self, sprite: np.ndarray, where: str, bottom_extra: int = 0) -> tuple[int, int]:
        m = int(round(self.cfg.margin_px))
        h, w = sprite.shape[:2]
        x = {"left": m, "right": self.w - m - w, "center": (self.w - w) // 2}[where.split("_")[1]]
        y = m if where.startswith("top") else self.h - m - h - bottom_extra
        return x, y

    def apply(self, frame: np.ndarray, t: float, committed: int) -> np.ndarray:
        """Draw the enabled elements on an RGBA frame at time t with `committed` lines strung (in place)."""
        c = self.cfg
        if not self.enabled:
            return frame
        bar = int(round(c.bar_height_px)) if c.progress_bar else 0
        if c.progress_bar and self.total:
            self._bar(frame, min(committed, self.total) / self.total, bar)
        if c.counter:
            spr = text_sprite(
                self.counter_text(committed), c.counter_size_px, c.color, self.font, 600,
                c.backdrop_color, c.backdrop_opacity,
            )  # fmt: skip
            x, y = self._place(spr, c.counter_position, bar)
            if self.line_colors and self.total:
                k = min(max(committed, 0), self.total - 1)
                x = self._swatch(frame, x, y, spr.shape[0], self.line_colors[k], c.counter_position)
            blit_premul(frame, spr, x, y)
        if c.title and c.title_s > 0 and t < c.title_s:
            fade = min(t / TITLE_FADE_S, (c.title_s - t) / TITLE_FADE_S, 1.0)
            spr = text_sprite(
                c.title, c.title_size_px, c.color, self.font, 700, c.backdrop_color, c.backdrop_opacity
            )
            x = (self.w - spr.shape[1]) // 2
            y = int(round(TITLE_Y * self.h))
            blit_premul(frame, spr, x, y, max(fade, 0.0))
        if c.watermark:
            spr = text_sprite(c.watermark, c.watermark_size_px, c.color, self.font, 500)
            blit_premul(frame, spr, *self._place(spr, "bottom_right", bar), c.watermark_opacity)
        return frame

    def _swatch(self, frame: np.ndarray, x: int, y: int, h: int, color: str, where: str) -> int:
        """Colour swatch (disc with a light ring) of the thread being strung, beside the counter;
        returns the counter's x (shifted right when the counter is left-aligned)."""
        d = max(int(round(0.7 * h)), 6)
        gap = max(d // 3, 2)
        right = where.endswith("left")
        sx = x if right else x - d - gap
        sy = y + (h - d) // 2
        yy, xx = np.mgrid[0:d, 0:d]
        r = np.hypot(xx - (d - 1) / 2, yy - (d - 1) / 2)
        disc = np.clip(d / 2 - r, 0.0, 1.0)
        core = np.clip(d / 2 - 1.5 - r, 0.0, 1.0)
        spr = np.zeros((d, d, 4), np.float32)
        spr[..., :3] = np.array(hex_rgb("#ffffff"), np.float32) * (disc - core)[..., None]
        spr[..., :3] += np.array(hex_rgb(color), np.float32) * core[..., None]
        spr[..., 3] = disc * 255.0
        blit_premul(frame, np.clip(np.rint(spr), 0, 255).astype(np.uint8), sx, sy)
        return x + d + gap if right else x

    def _bar(self, frame: np.ndarray, fraction: float, height: int) -> None:
        """Thin progress bar along the bottom edge: dim track + filled part (sub-pixel end)."""
        c = self.cfg
        if height <= 0:
            return
        y0 = self.h - height
        track = np.array(hex_rgb(c.backdrop_color), np.float32)
        fill = np.array(hex_rgb(c.bar_color), np.float32)
        band = frame[y0:, :, :3].astype(np.float32)
        band = band * (1 - c.backdrop_opacity) + track * c.backdrop_opacity
        xf = fraction * self.w
        full = int(np.floor(xf))
        cover = np.zeros(self.w, np.float32)
        cover[:full] = 1.0
        if full < self.w:
            cover[full] = xf - full
        a = (cover * c.bar_opacity)[None, :, None]
        band = band * (1 - a) + fill * a
        frame[y0:, :, :3] = np.clip(np.rint(band), 0, 255).astype(np.uint8)
