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

Realism (docs/04 §3.2, task 2.6), all optional; with them off the output equals the preview:
- tangent contact: each end of a line touches the nail flank (offset r_pin perpendicular to the line,
  away from the inside of the V formed with the neighbouring line), so threads form bundles at nails;
- per-line jitter of darkness (brightness +-jitter, opacity +-opacity_jitter; fixed seed);
- fresh-line vibration: a just-hooked line (only when it took >= 0.1 s, i.e. < 10 lines/s) wobbles
  sideways with a decaying sine for 0.25 s, slightly darker, in the dynamic layer; it is committed to
  the accumulated layer once settled (sequence order is preserved).

`ColorThreadCanvas` (task 5.16, docs/04 §3.3): several coloured threads strung part by part (schema
v2 `order`) on the colour-filter model of the generator (`darkness.apply_filter_coverage`,
docs/03 §3.2): per-channel transmission T, seen colour = face_lin * T, so the last frame reproduces
`export.multicolor` preview (`compose_filter_rgb(render_transmission(...))`).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from numba import njit, prange

from stringart.config import PinNumbering
from stringart.generator.darkness import (
    apply_coverage,
    apply_filter_coverage,
    filter_strength,
    hex_to_linear_rgb,
    linear_to_srgb,
    srgb_to_linear,
    thread_cover,
)
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.lines import raster_ends, tangent_endpoints, wu_line
from stringart.geometry.pins import pin_positions_for_image
from stringart.render.scene import StaticLayers

VIB_DURATION_S = 0.25
VIB_MIN_LINE_S = 0.1  # vibrate only lines that took at least this long (< 10 lines/s)
VIB_FREQ_HZ = 14.0
VIB_TAU_S = 0.07
VIB_AMP_PX_PER_800 = 1.5  # amplitude at mid-line for an 800 px thread box (~1080p)
VIB_DARKEN = 0.3  # extra opacity right after hooking, decays with the wobble
VIB_SEGMENTS = 12

LUT_BITS = 16
_LUT_MAX = (1 << LUT_BITS) - 1
_SRGB_LUT = np.clip(
    np.rint(linear_to_srgb(np.arange(_LUT_MAX + 1, dtype=np.float32) / _LUT_MAX) * 255.0), 0, 255
).astype(np.uint8)
"""Linear [0, 1] quantized to 16 bits -> sRGB uint8 (error <= 1 level vs. exact encoding)."""


_U8_TO_LIN = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0).astype(np.float32)
"""sRGB uint8 -> linear float32."""


@njit(cache=True)
def _strand_into(
    frame: np.ndarray,
    pts: np.ndarray,
    alpha: float,
    thread_lin: np.ndarray,
    u8_lin: np.ndarray,
    lut: np.ndarray,
) -> None:
    """Draw a polyline (M, 2) in frame pixels over an RGBA frame with the shared darkness model:
    lin = lin * B + thread * (1 - B), B = 1 - min(alpha * coverage, 1) (Xiaolin Wu coverage)."""
    h, w = frame.shape[0], frame.shape[1]
    m = 2 * (max(w, h) + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    scale = np.float32(lut.shape[0] - 1)
    # gather all segments first: a pixel shared by consecutive segments (polyline joint) gets the sum of
    # their partial end coverages (capped at the full-pixel coverage sqrt(2)), applied once - exactly
    # what one straight segment through the joint would give
    total = 0
    all_idx = np.empty(m * max(pts.shape[0] - 1, 1), dtype=np.int64)
    all_cov = np.empty(m * max(pts.shape[0] - 1, 1), dtype=np.float32)
    for i in range(pts.shape[0] - 1):
        n = wu_line(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1], w, h, idx, cov)
        all_idx[total : total + n] = idx[:n]
        all_cov[total : total + n] = cov[:n]
        total += n
    order = np.argsort(all_idx[:total])
    j = 0
    while j < total:
        p = all_idx[order[j]]
        csum = all_cov[order[j]]
        j += 1
        while j < total and all_idx[order[j]] == p:
            csum += all_cov[order[j]]
            j += 1
        if csum > np.float32(1.4142135):
            csum = np.float32(1.4142135)
        a = thread_cover(alpha, csum)
        if a <= 0.0:
            continue
        y = p // w
        x = p - y * w
        b = np.float32(1.0 - a)
        for c in range(3):
            v = u8_lin[frame[y, x, c]] * b + thread_lin[c] * (np.float32(1.0) - b)
            if v > 1.0:
                v = np.float32(1.0)
            frame[y, x, c] = lut[int(v * scale + np.float32(0.5))]


@njit(cache=True)
def _filter_strand_into(
    frame: np.ndarray,
    pts: np.ndarray,
    alpha: float,
    strength: np.ndarray,
    u8_lin: np.ndarray,
    lut: np.ndarray,
) -> None:
    """`_strand_into` on the colour-filter model: lin_ch *= 1 - min(alpha * coverage, 1) * s_ch."""
    h, w = frame.shape[0], frame.shape[1]
    m = 2 * (max(w, h) + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    scale = np.float32(lut.shape[0] - 1)
    total = 0
    all_idx = np.empty(m * max(pts.shape[0] - 1, 1), dtype=np.int64)
    all_cov = np.empty(m * max(pts.shape[0] - 1, 1), dtype=np.float32)
    for i in range(pts.shape[0] - 1):
        n = wu_line(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1], w, h, idx, cov)
        all_idx[total : total + n] = idx[:n]
        all_cov[total : total + n] = cov[:n]
        total += n
    order = np.argsort(all_idx[:total])
    j = 0
    while j < total:
        p = all_idx[order[j]]
        csum = all_cov[order[j]]
        j += 1
        while j < total and all_idx[order[j]] == p:
            csum += all_cov[order[j]]
            j += 1
        if csum > np.float32(1.4142135):
            csum = np.float32(1.4142135)
        a = thread_cover(alpha, csum)
        if a <= 0.0:
            continue
        y = p // w
        x = p - y * w
        for c in range(3):
            v = u8_lin[frame[y, x, c]] * np.float32(1.0 - a * strength[c])
            frame[y, x, c] = lut[int(v * scale + np.float32(0.5))]


@njit(cache=True)
def _apply_color_lines(
    trans: np.ndarray,
    ends: np.ndarray,
    alphas: np.ndarray,
    strengths: np.ndarray,
    start: int,
    end: int,
    size: int,
) -> None:
    """Filter lines k in [start, end) into the transmission (3, S*S): T_ch *= 1 - a * s_k,ch."""
    m = 2 * (size + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for k in range(start, end):
        n = wu_line(ends[k, 0], ends[k, 1], ends[k, 2], ends[k, 3], size, size, idx, cov)
        apply_filter_coverage(trans, idx, cov, n, alphas[k], strengths[k])


@njit(cache=True)
def _apply_color_polyline(
    trans: np.ndarray, pts: np.ndarray, alpha: float, strength: np.ndarray, size: int
) -> None:
    """Filter a polyline (M, 2) into the transmission (3, S*S)."""
    m = 2 * (size + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for i in range(pts.shape[0] - 1):
        n = wu_line(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1], size, size, idx, cov)
        apply_filter_coverage(trans, idx, cov, n, alpha, strength)


@njit(cache=True, parallel=True)
def _compose_filter_box(
    dst: np.ndarray, trans: np.ndarray, face_lin: np.ndarray, face_u8: np.ndarray, lut: np.ndarray
) -> None:
    """dst[y, x] = sRGB(face_lin * T); untouched pixels (T = 1) copy face_u8."""
    size = dst.shape[0]
    scale = np.float32(lut.shape[0] - 1)
    for y in prange(size):
        for x in range(size):
            p = y * size + x
            if trans[0, p] >= 1.0 and trans[1, p] >= 1.0 and trans[2, p] >= 1.0:
                for c in range(3):
                    dst[y, x, c] = face_u8[y, x, c]
            else:
                for c in range(3):
                    v = face_lin[y, x, c] * np.float32(trans[c, p])
                    if v < 0.0:
                        v = np.float32(0.0)
                    elif v > 1.0:
                        v = np.float32(1.0)
                    dst[y, x, c] = lut[int(v * scale + np.float32(0.5))]


def _taut(
    path_ends: np.ndarray,
    first_xy: tuple[float, float],
    origin: tuple[float, float],
    line: int,
    tip: tuple[float, float],
    wrapping: bool,
) -> np.ndarray:
    """Taut thread (M, 2) frame px from the last hooked pin of a continuous path to `tip`."""
    ox, oy = origin
    k = path_ends.shape[0]
    if k == 0 or line < 0:
        return np.array([first_xy, tip], dtype=np.float64)
    if line >= k:
        e = path_ends[k - 1]
        return np.array([(e[2] + ox, e[3] + oy), tip], dtype=np.float64)
    e = path_ends[line]
    pts = [(e[0] + ox, e[1] + oy)]
    if wrapping:
        pts.append((e[2] + ox, e[3] + oy))
    pts.append(tip)
    return np.ascontiguousarray(np.array(pts, dtype=np.float64))


def encode_srgb_u8(linear: np.ndarray) -> np.ndarray:
    """Fast linear -> sRGB uint8 through a 16-bit lookup table."""
    idx = np.clip(linear, 0.0, 1.0) * np.float32(_LUT_MAX) + np.float32(0.5)
    return _SRGB_LUT[idx.astype(np.uint16)]


@njit(cache=True)
def _apply_lines(
    brightness: np.ndarray, ends: np.ndarray, alphas: np.ndarray, start: int, end: int, size: int
) -> None:
    """Multiply straight lines ends[k] = (x0, y0, x1, y1), k in [start, end), into the brightness buffer."""
    m = 2 * (size + 2)  # == geometry.lines.max_line_pixels(size)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for k in range(start, end):
        n = wu_line(ends[k, 0], ends[k, 1], ends[k, 2], ends[k, 3], size, size, idx, cov)
        apply_coverage(brightness, idx, cov, n, alphas[k])


@njit(cache=True)
def _apply_polyline(brightness: np.ndarray, pts: np.ndarray, alpha: float, size: int) -> None:
    """Multiply a polyline (M, 2) into the brightness buffer."""
    m = 2 * (size + 2)
    idx = np.empty(m, dtype=np.int64)
    cov = np.empty(m, dtype=np.float32)
    for i in range(pts.shape[0] - 1):
        n = wu_line(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1], size, size, idx, cov)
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
    """Layer 5 (accumulated threads) and layer 7 (dynamic threads) between `below` and `pins`."""

    def __init__(
        self,
        layers: StaticLayers,
        sequence: Sequence[int] | np.ndarray,
        num_pins: int,
        numbering: PinNumbering,
        opacity: float,
        resolution: int,
        thread_color: str,
        pin_radius_px: float = 0.0,
        jitter: float = 0.0,
        opacity_jitter: float = 0.0,
        vibration: bool = False,
        seed: int = 0,
    ) -> None:
        self._setup(layers, num_pins, numbering, opacity, resolution)
        self.sequence = self._check_path(sequence)
        k = self.num_lines

        # path-direction ends (for the pulled line); raster ends put the lower pin index first like chord()
        self.path_ends = tangent_endpoints(self.pins_local[self.sequence], pin_radius_px)
        self._raster_ends = raster_ends(self.pins_local, self.sequence, pin_radius_px)
        self._finish_setup(k, jitter, opacity_jitter, vibration, seed)
        self._thread_lin = hex_to_linear_rgb(thread_color).astype(np.float32)

    def _setup(
        self, layers: StaticLayers, num_pins: int, numbering: PinNumbering, opacity: float, resolution: int
    ) -> None:
        geo = layers.geometry
        if geo.thread_box is None or geo.resolution != resolution:
            raise ValueError(
                "static layers must be built with the generator resolution (scene_geometry(..., R))"
            )
        self.layers = layers
        self.num_pins = num_pins
        self.x0, self.y0, self.size = geo.thread_box
        scale = self.size / resolution
        self.alpha = float(opacity) * scale
        if self.alpha > 1.0:
            warnings.warn(
                f"alpha_render = {self.alpha:.2f} > 1: thread wider than a pixel is clamped "
                "(lower line_weight or the board size)",
                stacklevel=3,
            )
        # same expressions as export.render_preview -> identical pin coordinates
        self.pins_local = np.ascontiguousarray(
            pin_positions_for_image(num_pins, self.size, numbering, margin=PIN_MARGIN_PX * scale),
            dtype=np.float64,
        )

    def _check_path(self, sequence: Sequence[int] | np.ndarray) -> np.ndarray:
        seq = np.ascontiguousarray(np.asarray(sequence, dtype=np.int64))
        if seq.size and (seq.min() < 0 or seq.max() >= self.num_pins):
            raise ValueError("sequence must hold 0-based pin indices < num_pins")
        return seq

    def _finish_setup(self, k: int, jitter: float, opacity_jitter: float, vibration: bool, seed: int) -> None:
        rng = np.random.default_rng(seed)
        factor = (1.0 + jitter * rng.uniform(-1, 1, k)) * (1.0 + opacity_jitter * rng.uniform(-1, 1, k))
        self.alphas = np.ascontiguousarray(np.minimum(self.alpha * factor, 1.0))
        self.vibration = vibration
        self._vib_amp = VIB_AMP_PX_PER_800 * self.size / 800.0

        self.brightness = self._new_buffer()
        self.committed = 0

        box = (slice(self.y0, self.y0 + self.size), slice(self.x0, self.x0 + self.size))
        self._box = box
        self._face_u8 = np.ascontiguousarray(self.layers.below[box][..., :3])
        self._face_lin = srgb_to_linear(self._face_u8.astype(np.float32) / 255.0)
        ys, xs = np.nonzero(self.layers.pins[..., 3])
        self._pin_px = (ys, xs)
        self._pin_src = self.layers.pins[ys, xs].astype(np.float32)

    # ------------------------------------------------------------ model hooks (ColorThreadCanvas overrides)

    def _new_buffer(self) -> np.ndarray:
        return np.ones(self.size * self.size, dtype=np.float64)

    def _add_lines(self, buf: np.ndarray, start: int, end: int) -> None:
        _apply_lines(buf, self._raster_ends, self.alphas, start, end, self.size)

    def _add_polyline(self, buf: np.ndarray, pts: np.ndarray, alpha: float, line: int) -> None:
        _apply_polyline(buf, pts, alpha, self.size)

    def _compose(self, dst: np.ndarray, buf: np.ndarray) -> None:
        _compose_box(dst, buf, self._face_lin, self._face_u8, self._thread_lin, _SRGB_LUT)

    @property
    def num_lines(self) -> int:
        """Total lines in the sequence."""
        return max(len(self.sequence) - 1, 0)

    def commit_to(self, k: int) -> None:
        """String lines [committed, k) into the accumulated layer (k clamped). Lines can only be added."""
        k = min(max(int(k), 0), self.num_lines)
        if k < self.committed:
            raise ValueError(f"cannot un-commit lines ({k} < {self.committed}); the layer is append-only")
        if k > self.committed:
            self._add_lines(self.brightness, self.committed, k)
            self.committed = k

    def thread_rgb(self) -> np.ndarray:
        """Board face with the committed threads inside the S x S box, uint8 (S, S, 3)."""
        out = np.empty((self.size, self.size, 3), dtype=np.uint8)
        self._compose(out, self.brightness)
        return out

    def active_end(self, progress: float, line: int | None = None) -> tuple[float, float] | None:
        """Frame coordinates of the moving thread end while `line` (default: next uncommitted) is pulled."""
        k = self.committed if line is None else line
        if k >= self.num_lines or progress <= 0.0:
            return None
        e = self.path_ends[k]
        f = min(progress, 1.0)
        return float(e[0] + f * (e[2] - e[0]) + self.x0), float(e[1] + f * (e[3] - e[1]) + self.y0)

    def _vibrating_since(self, drawn: int, t: float, line_end: np.ndarray, line_dur: np.ndarray) -> int:
        """Index of the oldest line among [committed, drawn) still vibrating at time t (drawn if none)."""
        first = drawn
        k = drawn - 1
        while k >= self.committed and t - line_end[k] < VIB_DURATION_S:
            if line_dur[k] >= VIB_MIN_LINE_S:
                first = k
            k -= 1
        return first

    def _wobble(self, k: int, age: float) -> tuple[np.ndarray, float]:
        e = self._raster_ends[k]
        a, b = e[:2], e[2:]
        d = b - a
        n = np.array([-d[1], d[0]]) / max(float(np.hypot(d[0], d[1])), 1e-9)
        decay = float(np.exp(-age / VIB_TAU_S))
        s = np.linspace(0.0, 1.0, VIB_SEGMENTS + 1)[:, None]
        disp = self._vib_amp * decay * np.cos(2 * np.pi * VIB_FREQ_HZ * age) * np.sin(np.pi * s)
        pts = np.ascontiguousarray(a + s * d + disp * n)
        return pts, min(float(self.alphas[k]) * (1.0 + VIB_DARKEN * decay), 1.0)

    def render_frame(
        self,
        out: np.ndarray | None = None,
        drawn: int | None = None,
        progress: float = 0.0,
        t: float | None = None,
        line_end: np.ndarray | None = None,
        line_dur: np.ndarray | None = None,
    ) -> np.ndarray:
        """Full frame RGBA: below + threads + dynamic threads + pins.

        `drawn` lines are visible (default: all committed so far); line `drawn` is being pulled by
        `progress`. With vibration on and timing (t, line_end, line_dur) given, recently hooked slow
        lines wobble in the dynamic layer and are committed only once settled.
        """
        drawn = self.committed if drawn is None else min(max(int(drawn), self.committed), self.num_lines)
        timed = t is not None and line_end is not None and line_dur is not None
        stable = self._vibrating_since(drawn, t, line_end, line_dur) if self.vibration and timed else drawn
        self.commit_to(stable)

        pulling = progress > 0.0 and drawn < self.num_lines
        b = self.brightness.copy() if (drawn > self.committed or pulling) else self.brightness
        for k in range(self.committed, drawn):
            age = t - float(line_end[k]) if timed else VIB_DURATION_S
            if self.vibration and timed and age < VIB_DURATION_S and line_dur[k] >= VIB_MIN_LINE_S:
                pts, a = self._wobble(k, max(age, 0.0))
                self._add_polyline(b, pts, a, k)
            else:
                self._add_lines(b, k, k + 1)
        if pulling:
            e = self.path_ends[drawn]
            f = min(progress, 1.0)
            seg = np.array([[e[0], e[1]], [e[0] + f * (e[2] - e[0]), e[1] + f * (e[3] - e[1])]])
            self._add_polyline(b, seg, float(self.alphas[drawn]), drawn)

        if out is None:
            out = self.layers.below.copy()
        else:
            out[...] = self.layers.below
        self._compose(out[self._box], b)
        ys, xs = self._pin_px
        a = self._pin_src[:, 3:4] / 255.0
        dst = out[ys, xs, :3].astype(np.float32)
        out[ys, xs, :3] = np.clip(np.rint(self._pin_src[:, :3] + dst * (1.0 - a)), 0, 255).astype(np.uint8)
        return out

    # ------------------------------------------------------------ strands in frame space (task 3.4)

    def pin_frame(self, pin: int) -> tuple[float, float]:
        """Frame coordinates of a pin (0-based index), exactly where the thread layer draws it."""
        p = self.pins_local[pin]
        return float(p[0] + self.x0), float(p[1] + self.y0)

    def taut_path(self, line: int, tip: tuple[float, float], wrapping: bool = False) -> np.ndarray:
        """Taut thread (M, 2) in frame px from the last hooked pin to the fingertip `tip`.

        `line` is the line being strung: it starts at its departure contact on the nail flank (same
        point the accumulated layer uses). While `wrapping` the target pin, the thread folds at the
        target's arrival contact. Before the first line it starts at the first pin; after the last
        line, at the last line's arrival contact."""
        first = self.pin_frame(int(self.sequence[0])) if self.sequence.size else tip
        return _taut(self.path_ends[: self.num_lines], first, (self.x0, self.y0), line, tip, wrapping)

    def line_alpha(self, line: int) -> float:
        """Darkness factor of a line (with jitter); the mean alpha outside the sequence."""
        return float(self.alphas[line]) if 0 <= line < self.num_lines else self.alpha

    def draw_strand(self, out: np.ndarray, pts: np.ndarray, alpha: float) -> None:
        """Draw a thread polyline (frame px) over `out` (RGBA uint8, in place) with the darkness model;
        works anywhere in the frame (rim, table), unlike the S x S thread box."""
        pts = np.ascontiguousarray(np.asarray(pts, dtype=np.float64))
        if pts.shape[0] >= 2 and alpha > 0:
            _strand_into(out, pts, float(min(alpha, 1.0)), self._thread_lin, _U8_TO_LIN, _SRGB_LUT)

    def compose(self, out: np.ndarray | None = None, progress: float = 0.0) -> np.ndarray:
        """Frame with the committed lines and the next line pulled by `progress` (no vibration)."""
        return self.render_frame(out, self.committed, progress)


class ColorThreadCanvas(ThreadCanvas):
    """Coloured threads strung part by part (schema v2), colour-filter model (docs/04 §3.3).

    Global line g is line `g - part_start[p]` of part p in stringing order; each thread's ends are
    computed on its whole path (tangent contact uses the neighbouring lines of the same thread), so
    the final transmission equals `darkness.render_transmission` of the threads (up to the order of
    the per-pixel products). `brightness` holds the transmission (3, S*S). The board face is the
    background: seen colour = face_lin * T. `part(p)` gives the per-part view used by the hand."""

    def __init__(
        self,
        layers: StaticLayers,
        threads: Sequence[tuple[Sequence[int] | np.ndarray, str]],
        parts: Sequence[tuple[int, int, int]],
        num_pins: int,
        numbering: PinNumbering,
        opacity: float,
        resolution: int,
        pin_radius_px: float = 0.0,
        jitter: float = 0.0,
        opacity_jitter: float = 0.0,
        vibration: bool = False,
        seed: int = 0,
    ) -> None:
        self._setup(layers, num_pins, numbering, opacity, resolution)
        paths = [self._check_path(seq) for seq, _ in threads]
        self.colors = [str(c) for _, c in threads]
        self.parts = [(int(k), int(a), int(b)) for k, a, b in parts]
        t_path = [tangent_endpoints(self.pins_local[q], pin_radius_px) for q in paths]
        t_raster = [raster_ends(self.pins_local, q, pin_radius_px) for q in paths]
        strengths = [filter_strength(c) for c in self.colors]
        pe, re, st, th, frm = [], [], [], [], []
        starts = [0]
        for k, a, b in self.parts:
            if not (0 <= k < len(paths) and 0 <= a < b <= len(paths[k]) - 1):
                raise ValueError(f"part {(k, a, b)} does not fit the threads")
            pe.append(t_path[k][a:b])
            re.append(t_raster[k][a:b])
            st.append(np.repeat(strengths[k][None, :], b - a, axis=0))
            th.append(np.full(b - a, k, dtype=np.int64))
            frm.append(np.stack([paths[k][a:b], paths[k][a + 1 : b + 1]], axis=1))
            starts.append(starts[-1] + b - a)
        cat = lambda xs, shape: np.ascontiguousarray(np.concatenate(xs)) if xs else np.zeros(shape)  # noqa: E731
        self.path_ends = cat(pe, (0, 4))
        self._raster_ends = cat(re, (0, 4))
        self._strengths = cat(st, (0, 3))
        self.line_thread = cat(th, (0,)).astype(np.int64)
        self.line_pins = cat(frm, (0, 2)).astype(np.int64)  # 0-based (from, to) of each global line
        self.part_start = np.asarray(starts, dtype=np.int64)
        self.paths = paths
        first = paths[self.parts[0][0]][self.parts[0][1] :] if self.parts else np.zeros(1, np.int64)
        self.sequence = np.ascontiguousarray(first)  # first part's path (camera focus, first knot)
        self._num = int(starts[-1])
        self._finish_setup(self._num, jitter, opacity_jitter, vibration, seed)
        self._strand_strength = [np.ascontiguousarray(s) for s in strengths]

    @property
    def num_lines(self) -> int:
        """Lines of all parts."""
        return self._num

    @property
    def transmission(self) -> np.ndarray:
        """Committed per-channel transmission (3, S, S)."""
        return self.brightness.reshape(3, self.size, self.size)

    def part_of(self, line: int) -> int:
        """Part of global line `line` (the last part past the end)."""
        return int(np.clip(np.searchsorted(self.part_start, line, side="right") - 1, 0, len(self.parts) - 1))

    def line_color(self, line: int) -> str:
        """Colour of global line `line`."""
        return self.colors[int(self.line_thread[min(max(line, 0), self._num - 1)])]

    def part(self, p: int) -> PartView:
        """View of part p (its own continuous path, colour and local line numbers) for the hand."""
        return PartView(self, p)

    def _new_buffer(self) -> np.ndarray:
        return np.ones((3, self.size * self.size), dtype=np.float64)

    def _add_lines(self, buf: np.ndarray, start: int, end: int) -> None:
        _apply_color_lines(buf, self._raster_ends, self.alphas, self._strengths, start, end, self.size)

    def _add_polyline(self, buf: np.ndarray, pts: np.ndarray, alpha: float, line: int) -> None:
        _apply_color_polyline(buf, np.ascontiguousarray(pts), alpha, self._strengths[line], self.size)

    def _compose(self, dst: np.ndarray, buf: np.ndarray) -> None:
        _compose_filter_box(dst, buf, self._face_lin, self._face_u8, _SRGB_LUT)

    def taut_path(self, line: int, tip: tuple[float, float], wrapping: bool = False) -> np.ndarray:
        """Taut thread of the part holding global line `line`."""
        p = self.part_of(line)
        return self.part(p).taut_path(line - int(self.part_start[p]), tip, wrapping)

    def draw_strand(self, out: np.ndarray, pts: np.ndarray, alpha: float, thread: int = 0) -> None:
        """Draw a polyline of thread `thread`'s colour over `out` (filter model, in place)."""
        pts = np.ascontiguousarray(np.asarray(pts, dtype=np.float64))
        if pts.shape[0] >= 2 and alpha > 0:
            _filter_strand_into(
                out, pts, float(min(alpha, 1.0)), self._strand_strength[thread], _U8_TO_LIN, _SRGB_LUT
            )


class PartView:
    """One colour part of a `ColorThreadCanvas`, with the `ThreadCanvas` strand API the hand layers
    use (local line numbers, the part's own colour)."""

    def __init__(self, canvas: ColorThreadCanvas, p: int) -> None:
        self.canvas = canvas
        self.index = p
        self.thread, a, b = canvas.parts[p]
        self.offset = int(canvas.part_start[p])
        self.num_lines = b - a
        self.sequence = canvas.paths[self.thread][a : b + 1]
        self.color = canvas.colors[self.thread]
        self.alpha = canvas.alpha

    def pin_frame(self, pin: int) -> tuple[float, float]:
        """Frame coordinates of a pin."""
        return self.canvas.pin_frame(pin)

    def line_alpha(self, line: int) -> float:
        """Darkness factor of local line `line` (the mean alpha outside the part)."""
        if 0 <= line < self.num_lines:
            return float(self.canvas.alphas[self.offset + line])
        return self.alpha

    def taut_path(self, line: int, tip: tuple[float, float], wrapping: bool = False) -> np.ndarray:
        """Taut thread from the part's last hooked pin to `tip` (local line numbers)."""
        c = self.canvas
        ends = c.path_ends[self.offset : self.offset + self.num_lines]
        first = c.pin_frame(int(self.sequence[0]))
        return _taut(ends, first, (c.x0, c.y0), line, tip, wrapping)

    def draw_strand(self, out: np.ndarray, pts: np.ndarray, alpha: float) -> None:
        """Draw a polyline in the part's colour."""
        self.canvas.draw_strand(out, pts, alpha, self.thread)
