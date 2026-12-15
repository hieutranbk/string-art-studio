"""Chord rasterization (Xiaolin Wu, numba) + optional CSR cache.
Spec: docs/03 §3, §4.1. Roadmap task 1.3.

Coverage convention: Wu's per-column weights are multiplied by sqrt(1 + gradient^2), so the
coverage of a pixel approximates the length (in px) of the thread path inside it. Hence
c in [0, sqrt(2)] and the sum of coverage along a chord equals its Euclidean length.
Pixel centers are at integer coordinates (same as geometry.pins); flat index = y * width + x.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

COV_MAX = math.sqrt(2.0)
"""Upper bound of per-pixel coverage (diagonal through a pixel center)."""
COV_UINT8_SCALE = 255.0 / COV_MAX
"""Quantization factor for the uint8 CSR cache: q = round(c * COV_UINT8_SCALE)."""


def max_line_pixels(resolution: int) -> int:
    """Buffer size that fits any line on an R x R image (2 pixels per major-axis column)."""
    return 2 * (int(resolution) + 2)


@njit(cache=True)
def _plot(
    px: int, py: int, w: float, width: int, height: int, out_idx: np.ndarray, out_cov: np.ndarray, n: int
) -> int:
    if w > 0.0 and 0 <= px < width and 0 <= py < height:
        out_idx[n] = py * width + px
        out_cov[n] = w
        n += 1
    return n


@njit(cache=True)
def wu_line(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: int,
    height: int,
    out_idx: np.ndarray,
    out_cov: np.ndarray,
) -> int:
    """Rasterize segment (x0,y0)-(x1,y1) into preallocated buffers; returns pixel count.

    out_idx: int64 flat indices, out_cov: float32 coverage (see module docstring).
    Each pixel appears at most once; pixels outside the image are dropped.
    """
    steep = abs(y1 - y0) > abs(x1 - x0)
    if steep:
        x0, y0 = y0, x0
        x1, y1 = y1, x1
    if x0 > x1:
        x0, x1 = x1, x0
        y0, y1 = y1, y0
    dx = x1 - x0
    if dx <= 0.0:
        return 0
    g = (y1 - y0) / dx
    scale = math.sqrt(1.0 + g * g)
    # in the swapped (steep) frame the image is transposed
    w_img = height if steep else width
    h_img = width if steep else height
    n = 0

    xp0 = int(math.floor(x0 + 0.5))
    xp1 = int(math.floor(x1 + 0.5))

    if xp0 == xp1:  # very short segment inside one column
        ym = 0.5 * (y0 + y1)
        a = int(math.floor(ym))
        f = ym - a
        w = dx * scale
        if steep:
            n = _plot(a, xp0, (1.0 - f) * w, width, height, out_idx, out_cov, n)
            n = _plot(a + 1, xp0, f * w, width, height, out_idx, out_cov, n)
        else:
            n = _plot(xp0, a, (1.0 - f) * w, width, height, out_idx, out_cov, n)
            n = _plot(xp0, a + 1, f * w, width, height, out_idx, out_cov, n)
        return n

    # first endpoint column (partial weight)
    y = y0 + g * (xp0 - x0)
    a = int(math.floor(y))
    f = y - a
    w = ((xp0 + 0.5) - x0) * scale
    if steep:
        n = _plot(a, xp0, (1.0 - f) * w, width, height, out_idx, out_cov, n)
        n = _plot(a + 1, xp0, f * w, width, height, out_idx, out_cov, n)
    else:
        n = _plot(xp0, a, (1.0 - f) * w, width, height, out_idx, out_cov, n)
        n = _plot(xp0, a + 1, f * w, width, height, out_idx, out_cov, n)

    # interior columns (full weight); fast path when every pixel is inside the image
    k0 = xp0 + 1
    k1 = xp1  # exclusive
    if k1 > k0:
        ys = y0 + g * (k0 - x0)
        ye = y0 + g * (k1 - 1 - x0)
        fast = k0 >= 0 and k1 <= w_img and min(ys, ye) >= 0.0 and max(ys, ye) < h_img - 1
        y = ys
        if fast and steep:
            for k in range(k0, k1):
                a = int(y)  # y >= 0, truncation == floor
                f = y - a
                c1 = f * scale
                out_idx[n] = k * width + a
                out_cov[n] = scale - c1
                # branchless: always write the second pixel, keep it only if c1 > 0
                out_idx[n + 1] = k * width + a + 1
                out_cov[n + 1] = c1
                n += 1 + (c1 > 0.0)
                y += g
        elif fast:
            for k in range(k0, k1):
                a = int(y)
                f = y - a
                c1 = f * scale
                out_idx[n] = a * width + k
                out_cov[n] = scale - c1
                # branchless: always write the second pixel, keep it only if c1 > 0
                out_idx[n + 1] = (a + 1) * width + k
                out_cov[n + 1] = c1
                n += 1 + (c1 > 0.0)
                y += g
        else:
            for k in range(k0, k1):
                y = y0 + g * (k - x0)
                a = int(math.floor(y))
                f = y - a
                if steep:
                    n = _plot(a, k, (1.0 - f) * scale, width, height, out_idx, out_cov, n)
                    n = _plot(a + 1, k, f * scale, width, height, out_idx, out_cov, n)
                else:
                    n = _plot(k, a, (1.0 - f) * scale, width, height, out_idx, out_cov, n)
                    n = _plot(k, a + 1, f * scale, width, height, out_idx, out_cov, n)

    # second endpoint column (partial weight)
    y = y0 + g * (xp1 - x0)
    a = int(math.floor(y))
    f = y - a
    w = (x1 - (xp1 - 0.5)) * scale
    if steep:
        n = _plot(a, xp1, (1.0 - f) * w, width, height, out_idx, out_cov, n)
        n = _plot(a + 1, xp1, f * w, width, height, out_idx, out_cov, n)
    else:
        n = _plot(xp1, a, (1.0 - f) * w, width, height, out_idx, out_cov, n)
        n = _plot(xp1, a + 1, f * w, width, height, out_idx, out_cov, n)
    return n


@njit(cache=True)
def chord(
    pins_xy: np.ndarray, i: int, j: int, resolution: int, out_idx: np.ndarray, out_cov: np.ndarray
) -> int:
    """Rasterize the chord between pins i and j (order-independent) on an R x R image."""
    if i > j:
        i, j = j, i
    return wu_line(
        pins_xy[i, 0], pins_xy[i, 1], pins_xy[j, 0], pins_xy[j, 1], resolution, resolution, out_idx, out_cov
    )


@njit(cache=True)
def perp_unit(ux: float, uy: float, vx: float, vy: float) -> tuple[float, float]:
    """Unit component of v perpendicular to the unit vector u; (0, 0) when they are parallel."""
    d = vx * ux + vy * uy
    wx = vx - d * ux
    wy = vy - d * uy
    n = math.sqrt(wx * wx + wy * wy)
    if n > 1e-9:
        return wx / n, wy / n
    return 0.0, 0.0


@njit(cache=True)
def unit(ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    """Unit vector from a to b ((0, 0) for coincident points)."""
    dx = bx - ax
    dy = by - ay
    n = max(math.sqrt(dx * dx + dy * dy), 1e-12)
    return dx / n, dy / n


def _perp_towards(base: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Unit component of `other` perpendicular to unit vectors `base` (rows), 0 when parallel."""
    v = other - np.sum(other * base, axis=1, keepdims=True) * base
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-12), 0.0)


def tangent_endpoints(points: np.ndarray, radius: float) -> np.ndarray:
    """Path segment ends (K, 4) = (start x, y, end x, y) touching nail flanks of radius `radius`.

    For A -> B -> C the arriving segment touches B offset by r away from the outgoing direction and the
    leaving segment touches B offset by r away from the incoming direction (a taut thread wrapped
    around the outside of the nail, docs/03 §3.1). The first start and the last end stay at the pin
    centres. Shared by the generator (preview, metrics, greedy) and the video canvas.
    """
    points = np.asarray(points, dtype=np.float64)
    k = len(points) - 1
    ends = np.empty((max(k, 0), 4))
    if k <= 0:
        return ends
    ends[:, 0:2] = points[:-1]
    ends[:, 2:4] = points[1:]
    if radius <= 0 or k < 2:
        return ends
    d = np.diff(points, axis=0)
    u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    u_in, u_out = u[:-1], u[1:]  # at interior vertices 1..k-1
    ends[:-1, 2:4] -= radius * _perp_towards(u_in, u_out)  # arrival at the vertex
    ends[1:, 0:2] -= radius * _perp_towards(u_out, -u_in)  # departure from the vertex
    return ends


def raster_ends(pins_xy: np.ndarray, sequence: np.ndarray, radius: float) -> np.ndarray:
    """Tangent segment ends of a 0-based pin path, ordered for rasterization like `chord` (the end at
    the lower pin index first), so that radius 0 reproduces `chord` exactly. (K, 4) float64."""
    seq = np.asarray(sequence, dtype=np.int64)
    ends = tangent_endpoints(np.asarray(pins_xy, dtype=np.float64)[seq], radius)
    if len(seq) > 1:
        swap = seq[:-1] > seq[1:]
        ends[swap] = ends[swap][:, [2, 3, 0, 1]]
    return np.ascontiguousarray(ends)


def line_pixels(x0: float, y0: float, x1: float, y1: float, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Convenience (allocating) wrapper: (flat int64 indices, float32 coverage)."""
    idx = np.empty(max_line_pixels(resolution), dtype=np.int64)
    cov = np.empty(max_line_pixels(resolution), dtype=np.float32)
    n = wu_line(float(x0), float(y0), float(x1), float(y1), resolution, resolution, idx, cov)
    return idx[:n].copy(), cov[:n].copy()


def chord_pixels(pins_xy: np.ndarray, i: int, j: int, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Convenience (allocating) wrapper around `chord`."""
    idx = np.empty(max_line_pixels(resolution), dtype=np.int64)
    cov = np.empty(max_line_pixels(resolution), dtype=np.float32)
    n = chord(np.ascontiguousarray(pins_xy, dtype=np.float64), int(i), int(j), resolution, idx, cov)
    return idx[:n].copy(), cov[:n].copy()


# ---------------------------------------------------------------- CSR cache


@njit(cache=True)
def pair_index(i: int, j: int, num_pins: int) -> int:
    """Index of unordered pair {i, j} (i != j) in the upper-triangle enumeration."""
    if i > j:
        i, j = j, i
    return i * num_pins - i * (i + 1) // 2 + (j - i - 1)


def num_pairs(num_pins: int) -> int:
    """Number of unordered pin pairs."""
    return num_pins * (num_pins - 1) // 2


@njit(cache=True)
def _build_csr(
    pins_xy: np.ndarray, resolution: int, buf_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pins = pins_xy.shape[0]
    n_pairs = n_pins * (n_pins - 1) // 2
    buf_idx = np.empty(buf_len, dtype=np.int64)
    buf_cov = np.empty(buf_len, dtype=np.float32)
    offsets = np.zeros(n_pairs + 1, dtype=np.int64)
    k = 0
    for i in range(n_pins):
        for j in range(i + 1, n_pins):
            offsets[k + 1] = offsets[k] + chord(pins_xy, i, j, resolution, buf_idx, buf_cov)
            k += 1
    idx = np.empty(offsets[-1], dtype=np.uint32)
    cov = np.empty(offsets[-1], dtype=np.uint8)
    k = 0
    for i in range(n_pins):
        for j in range(i + 1, n_pins):
            n = chord(pins_xy, i, j, resolution, buf_idx, buf_cov)
            o = offsets[k]
            for t in range(n):
                idx[o + t] = buf_idx[t]
                q = math.floor(buf_cov[t] * (255.0 / math.sqrt(2.0)) + 0.5)
                cov[o + t] = min(q, 255)
            k += 1
    return offsets, idx, cov


@dataclass(frozen=True)
class LineCache:
    """All chords in CSR form: pair k = pair_index(i, j) spans idx/cov[offsets[k]:offsets[k+1]]."""

    num_pins: int
    resolution: int
    offsets: np.ndarray  # int64, (num_pairs + 1,)
    idx: np.ndarray  # uint32 flat pixel indices
    cov: np.ndarray  # uint8, coverage * COV_UINT8_SCALE

    def get(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        """(int64 indices, float32 coverage) of chord {i, j}."""
        k = pair_index(int(i), int(j), self.num_pins)
        a, b = self.offsets[k], self.offsets[k + 1]
        return self.idx[a:b].astype(np.int64), self.cov[a:b].astype(np.float32) / np.float32(COV_UINT8_SCALE)

    @property
    def nbytes(self) -> int:
        """Memory footprint of the arrays."""
        return self.offsets.nbytes + self.idx.nbytes + self.cov.nbytes


def build_line_cache(pins_xy: np.ndarray, resolution: int) -> LineCache:
    """Precompute every chord i<j (docs/03 §4.1)."""
    if resolution >= 2**16:
        raise ValueError("resolution too large for uint32 pixel indices")
    xy = np.ascontiguousarray(pins_xy, dtype=np.float64)
    offsets, idx, cov = _build_csr(xy, resolution, max_line_pixels(resolution))
    return LineCache(xy.shape[0], resolution, offsets, idx, cov)


def line_cache_path(pins_xy: np.ndarray, resolution: int, cache_dir: Path) -> Path:
    """cache_dir/lines_N{N}_R{R}_{hash}.npz; hash covers pin coordinates (numbering, margin)."""
    xy = np.ascontiguousarray(np.round(pins_xy, 6), dtype=np.float64)
    h = hashlib.sha1(xy.tobytes()).hexdigest()[:10]
    return Path(cache_dir) / f"lines_N{xy.shape[0]}_R{resolution}_{h}.npz"


def load_or_build_line_cache(pins_xy: np.ndarray, resolution: int, cache_dir: Path) -> LineCache:
    """Load the CSR cache from disk, or build and save it."""
    path = line_cache_path(pins_xy, resolution, cache_dir)
    if path.is_file():
        with np.load(path) as z:
            return LineCache(int(z["num_pins"]), int(z["resolution"]), z["offsets"], z["idx"], z["cov"])
    cache = build_line_cache(pins_xy, resolution)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        num_pins=cache.num_pins,
        resolution=cache.resolution,
        offsets=cache.offsets,
        idx=cache.idx,
        cov=cache.cov,
    )
    tmp.replace(path)
    return cache
