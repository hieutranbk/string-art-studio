"""Generator v2 (tasks 5.1, 5.2): candidate lines, log-domain line matrix, relaxed solve.
Spec: docs/09 §0, §A.

The shared darkness model B_i = prod_j (1 - a_ij)^{x_j}, a_ij = thread_cover(alpha, c_ij), is exactly
linear after taking logs:

    -log B_i = sum_j x_j * w_ij,   w_ij = -log(1 - a_ij)

so A' (pixels x candidate lines, entries w_ij) with A' x reproduces the renderer: B = exp(-A' x),
x_j = how many times line j is strung. Coverage c_ij comes from the same Xiaolin Wu rasterizer as the
greedy solver (`geometry.lines.chord`), the cover from `generator.darkness.thread_cover`.

Storage: `scipy.sparse.csc_array`, float32 values, int32 indices (int64 indptr only past 2^31
non-zeros). Building is two numba passes (count, then fill in parallel), after a cheap analytic
memory estimate so oversized boards fail fast with a clear message.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numba
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from stringart.generator.darkness import thread_cover
from stringart.geometry.lines import chord

MAX_COVER = 1.0 - 1e-7  # a = 1 would give w = inf; B = exp(-16.1) ~ 1e-7 instead of 0
NNZ_PER_STEP = 2.0  # Wu touches ~2 pixels per major-axis step (estimate only)


# ---------------------------------------------------------------- candidates


def candidate_pairs(
    num_pins: int,
    min_distance: int,
    max_candidates: int = 0,
    seed: int = 0,
    include: np.ndarray | None = None,
) -> np.ndarray:
    """Candidate lines as (M, 2) int32 pin pairs i < j, in upper-triangle order.

    Every pair whose ring distance is >= `min_distance` (same rule as the greedy solver), or the
    pairs given in `include` (e.g. the best lines of a coarse solve). `max_candidates` > 0 keeps a
    seeded random subset of that size (order preserved)."""
    n = int(num_pins)
    if include is not None:
        pairs = np.sort(np.asarray(include, dtype=np.int64).reshape(-1, 2), axis=1)
        if pairs.size and (pairs.min() < 0 or pairs.max() >= n or np.any(pairs[:, 0] == pairs[:, 1])):
            raise ValueError("include: pin indices must be distinct and in [0, num_pins)")
        key = pairs[:, 0] * n + pairs[:, 1]
        _, first = np.unique(key, return_index=True)
        pairs = pairs[np.sort(first)]
    else:
        i, j = np.triu_indices(n, k=1)
        d = j - i
        ring = np.minimum(d, n - d)
        keep = ring >= max(int(min_distance), 1)
        pairs = np.stack([i[keep], j[keep]], axis=1)
    if 0 < max_candidates < len(pairs):
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(pairs), size=int(max_candidates), replace=False))
        pairs = pairs[pick]
    return np.ascontiguousarray(pairs, dtype=np.int32)


# ---------------------------------------------------------------- memory estimate


def estimate_nnz(pins_xy: np.ndarray, pairs: np.ndarray) -> int:
    """Approximate non-zeros of the line matrix (~2 pixels per major-axis step of each chord)."""
    xy = np.asarray(pins_xy, dtype=np.float64)
    p = np.asarray(pairs, dtype=np.int64)
    if p.size == 0:
        return 0
    delta = np.abs(xy[p[:, 0]] - xy[p[:, 1]])
    return int(np.sum(NNZ_PER_STEP * (np.max(delta, axis=1) + 1.0)))


def estimate_bytes(nnz: int, num_columns: int) -> int:
    """Bytes of a CSC float32 matrix with `nnz` entries (int32 indices; int64 past 2^31 entries)."""
    idx_bytes = 4 if nnz < 2**31 else 8
    return int(nnz) * (4 + idx_bytes) + (int(num_columns) + 1) * idx_bytes


# ---------------------------------------------------------------- build


@njit(cache=True)
def _count(pins_xy: np.ndarray, pairs: np.ndarray, resolution: int) -> np.ndarray:
    m = pairs.shape[0]
    counts = np.empty(m, dtype=np.int64)
    buf_len = 2 * (resolution + 2)
    idx = np.empty(buf_len, dtype=np.int64)
    cov = np.empty(buf_len, dtype=np.float32)
    for k in range(m):
        counts[k] = chord(pins_xy, pairs[k, 0], pairs[k, 1], resolution, idx, cov)
    return counts


@njit(cache=True, parallel=True)
def _fill(
    pins_xy: np.ndarray,
    pairs: np.ndarray,
    resolution: int,
    alpha: float,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
) -> None:
    buf_len = 2 * (resolution + 2)
    for k in prange(pairs.shape[0]):
        idx = np.empty(buf_len, dtype=np.int64)
        cov = np.empty(buf_len, dtype=np.float32)
        n = chord(pins_xy, pairs[k, 0], pairs[k, 1], resolution, idx, cov)
        order = np.argsort(idx[:n])  # canonical CSC: row indices sorted within each column
        start = indptr[k]
        for t in range(n):
            s = order[t]
            a = thread_cover(alpha, cov[s])
            if a > MAX_COVER:
                a = MAX_COVER
            indices[start + t] = idx[s]
            data[start + t] = -math.log1p(-a)


@dataclass(frozen=True)
class LineMatrix:
    """Log-domain line matrix A' (R*R x M) and the pin pair of each column."""

    matrix: sp.csc_array
    pairs: np.ndarray  # (M, 2) int32, i < j
    num_pins: int
    resolution: int
    alpha: float
    build_s: float

    @property
    def num_lines(self) -> int:
        """Number of candidate lines (columns)."""
        return int(self.pairs.shape[0])

    @property
    def nnz(self) -> int:
        """Stored entries."""
        return int(self.matrix.nnz)

    @property
    def nbytes(self) -> int:
        """Memory of the sparse arrays."""
        m = self.matrix
        return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)

    def log_darkness(self, x: np.ndarray) -> np.ndarray:
        """-log B = A' x, flat (R*R,) float64."""
        return np.asarray(self.matrix @ np.asarray(x, dtype=np.float64), dtype=np.float64)

    def brightness(self, x: np.ndarray) -> np.ndarray:
        """Canvas brightness B = exp(-A' x), (R, R) float64; same model as `render_brightness`."""
        r = self.resolution
        return np.exp(-self.log_darkness(x)).reshape(r, r)

    def column_of(self, i: int, j: int) -> int:
        """Column of the line between pins i and j (-1 when it is not a candidate)."""
        a, b = (i, j) if i < j else (j, i)
        hit = np.flatnonzero((self.pairs[:, 0] == a) & (self.pairs[:, 1] == b))
        return int(hit[0]) if hit.size else -1

    def counts_from_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """x: how many times each candidate line is strung by a 0-based pin sequence.

        Raises if the sequence uses a line that is not a candidate."""
        seq = np.asarray(sequence, dtype=np.int64)
        n = self.num_pins
        lut = np.full(n * n, -1, dtype=np.int64)
        lut[self.pairs[:, 0].astype(np.int64) * n + self.pairs[:, 1]] = np.arange(self.num_lines)
        a, b = np.minimum(seq[:-1], seq[1:]), np.maximum(seq[:-1], seq[1:])
        cols = lut[a * n + b]
        if np.any(cols < 0):
            k = int(np.flatnonzero(cols < 0)[0])
            raise ValueError(f"line {int(a[k])}-{int(b[k])} is not a candidate")
        return np.bincount(cols, minlength=self.num_lines).astype(np.float64)


def build_line_matrix(
    pins_xy: np.ndarray,
    pairs: np.ndarray,
    resolution: int,
    alpha: float,
    memory_limit_mb: float | None = None,
) -> LineMatrix:
    """Rasterize every candidate line into the log-domain matrix A' (see module docstring).

    Raises MemoryError before allocating when the estimated size exceeds `memory_limit_mb`."""
    t0 = time.perf_counter()
    xy = np.ascontiguousarray(pins_xy, dtype=np.float64)
    p = np.ascontiguousarray(pairs, dtype=np.int64)
    r = int(resolution)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("pairs must have shape (M, 2)")
    if memory_limit_mb is not None:
        est = estimate_bytes(estimate_nnz(xy, p), len(p))
        if est > memory_limit_mb * 2**20:
            raise MemoryError(
                f"line matrix for {len(p):,} candidate lines at {r} px needs ~{est / 2**20:,.0f} MB "
                f"(> linear.memory_limit_mb = {memory_limit_mb:g}); raise min_distance, set "
                "linear.max_candidates or lower the resolution"
            )
    counts = _count(xy, p, r)
    nnz = int(counts.sum())
    idx_dtype = np.int32 if nnz < 2**31 and r * r < 2**31 else np.int64
    indptr = np.zeros(len(p) + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices = np.empty(nnz, dtype=idx_dtype)  # filled in place: no int64 copy of the big array
    data = np.empty(nnz, dtype=np.float32)
    _fill(xy, p, r, float(alpha), indptr, indices, data)
    mat = sp.csc_array((data, indices, indptr.astype(idx_dtype)), shape=(r * r, len(p)))
    mat.has_sorted_indices = True
    return LineMatrix(
        matrix=mat,
        pairs=p.astype(np.int32),
        num_pins=int(xy.shape[0]),
        resolution=r,
        alpha=float(alpha),
        build_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------- relaxed solve (task 5.2)


@njit(cache=True, parallel=True)
def _matvec(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, x: np.ndarray, n_rows: int, n_chunks: int
) -> np.ndarray:
    """y = A x for CSC A: columns split in `n_chunks` chunks, each accumulating into its own buffer."""
    n_cols = indptr.shape[0] - 1
    bufs = np.zeros((n_chunks, n_rows), dtype=np.float64)
    step = (n_cols + n_chunks - 1) // n_chunks
    for c in prange(n_chunks):
        buf = bufs[c]
        for j in range(c * step, min((c + 1) * step, n_cols)):
            xj = x[j]
            if xj != 0.0:
                for k in range(indptr[j], indptr[j + 1]):
                    buf[indices[k]] += data[k] * xj
    out = np.zeros(n_rows, dtype=np.float64)
    for i in prange(n_rows):
        s = 0.0
        for c in range(n_chunks):
            s += bufs[c, i]
        out[i] = s
    return out


@njit(cache=True, parallel=True)
def _rmatvec(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, r: np.ndarray) -> np.ndarray:
    """g = A^T r for CSC A (one dot product per column)."""
    n_cols = indptr.shape[0] - 1
    g = np.empty(n_cols, dtype=np.float64)
    for j in prange(n_cols):
        s = 0.0
        for k in range(indptr[j], indptr[j + 1]):
            s += data[k] * r[indices[k]]
        g[j] = s
    return g


class _Op:
    """A' x and A'^T r through the numba kernels (the CSC arrays are shared, not copied)."""

    def __init__(self, lm: LineMatrix) -> None:
        m = lm.matrix
        self.indptr, self.indices, self.data = m.indptr, m.indices, m.data
        self.n_rows = m.shape[0]

    def mv(self, x: np.ndarray) -> np.ndarray:
        return _matvec(self.indptr, self.indices, self.data, x, self.n_rows, numba.get_num_threads())

    def rmv(self, r: np.ndarray) -> np.ndarray:
        return _rmatvec(self.indptr, self.indices, self.data, r)


def lipschitz(lm: LineMatrix, weights: np.ndarray, iters: int = 30, seed: int = 0) -> float:
    """L = ||W^{1/2} A'||_2^2 (largest eigenvalue of A'^T W A') by power iteration, + 2% margin."""
    op = _Op(lm)
    w = np.asarray(weights, dtype=np.float64).ravel()
    v = np.random.default_rng(seed).random(lm.num_lines) + 0.1  # positive start: A' >= 0
    lam = 0.0
    for _ in range(iters):
        u = op.rmv(w * op.mv(v))
        lam = float(np.linalg.norm(u))
        if lam == 0.0:
            return 1.0
        v = u / lam
    return 1.02 * lam


@dataclass(frozen=True)
class RelaxedResult:
    """Box-constrained least squares solution 0 <= x <= upper."""

    x: np.ndarray  # (M,) float64
    objective: np.ndarray  # f(x_k) per iteration, k = 0 (x = 0) .. iterations
    iterations: int
    restarts: int
    lipschitz: float
    elapsed_s: float

    @property
    def final(self) -> float:
        """f at the solution."""
        return float(self.objective[-1])


def objective(lm: LineMatrix, x: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    """f(x) = 1/2 sum_i w_i (A'x - t)_i^2."""
    r = _Op(lm).mv(np.asarray(x, dtype=np.float64)) - np.asarray(target, dtype=np.float64).ravel()
    return 0.5 * float(np.dot(np.asarray(weights, dtype=np.float64).ravel() * r, r))


def solve_relaxed(
    lm: LineMatrix,
    target: np.ndarray,
    weights: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-6,
    upper: float = 1.0,
    x0: np.ndarray | None = None,
    seed: int = 0,
    callback: Callable[[int, float], None] | None = None,
) -> RelaxedResult:
    """min_x 1/2 ||W^{1/2}(A'x - t)||^2 subject to 0 <= x <= upper (docs/09 §A.2, task 5.2).

    FISTA with a monotone restart: A'y is combined from the stored A'x_k, A'x_{k-1} (two sparse
    products per iteration). When a step raises f, it is discarded, the momentum is reset and a plain
    projected-gradient step is taken from x_k instead (that step never raises f for 1/L steps), so
    the objective history never increases. Stops after `max_iter` iterations or when the relative
    decrease over the last 10 iterations is below `tol`."""
    t0 = time.perf_counter()
    op = _Op(lm)
    t = np.asarray(target, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if t.shape[0] != op.n_rows or w.shape[0] != op.n_rows:
        raise ValueError(f"target / weights must have {op.n_rows} pixels")
    L = lipschitz(lm, w, seed=seed)
    step = 1.0 / L
    x = np.zeros(lm.num_lines) if x0 is None else np.clip(np.asarray(x0, dtype=np.float64), 0.0, upper)
    ax = op.mv(x)
    f = 0.5 * float(np.dot(w * (ax - t), ax - t))
    hist = [f]
    x_prev, ax_prev, mom = x.copy(), ax.copy(), 1.0
    restarts = 0
    it = 0
    for it in range(1, max_iter + 1):
        mom_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * mom * mom))
        beta = (mom - 1.0) / mom_next
        y = x + beta * (x - x_prev)
        ay = ax + beta * (ax - ax_prev)
        x_new = np.clip(y - step * op.rmv(w * (ay - t)), 0.0, upper)
        ax_new = op.mv(x_new)
        f_new = 0.5 * float(np.dot(w * (ax_new - t), ax_new - t))
        if f_new > f:  # restart: projected gradient step from x (monotone)
            restarts += 1
            mom_next = 1.0
            x_new = np.clip(x - step * op.rmv(w * (ax - t)), 0.0, upper)
            ax_new = op.mv(x_new)
            f_new = min(0.5 * float(np.dot(w * (ax_new - t), ax_new - t)), f)
            if f_new >= f:  # no progress possible at this precision
                x_new, ax_new = x, ax
        x_prev, ax_prev, x, ax, mom, f = x, ax, x_new, ax_new, mom_next, f_new
        hist.append(f)
        if callback is not None:
            callback(it, f)
        if it >= 10 and hist[-11] - f <= tol * max(abs(hist[-11]), 1e-30):
            break
    return RelaxedResult(
        x=x,
        objective=np.asarray(hist),
        iterations=it,
        restarts=restarts,
        lipschitz=L,
        elapsed_s=time.perf_counter() - t0,
    )


def lsmr_baseline(
    lm: LineMatrix, target: np.ndarray, weights: np.ndarray, upper: float = 1.0, maxiter: int = 500
) -> tuple[np.ndarray, float]:
    """Reference point: unconstrained weighted LS by scipy LSMR (at most `maxiter` iterations; the
    default min(m, n) would take tens of minutes at 600 px), clipped to [0, upper].

    Returns (x, f(x)); a box-feasible point the relaxed solver must match or beat."""
    from scipy.sparse.linalg import lsmr

    sw = np.sqrt(np.asarray(weights, dtype=np.float64).ravel())
    a = sp.diags_array(sw) @ lm.matrix.astype(np.float64)
    x = lsmr(a, sw * np.asarray(target, dtype=np.float64).ravel(), maxiter=maxiter)[0]
    x = np.clip(x, 0.0, upper)
    return x, objective(lm, x, target, weights)


# ---------------------------------------------------------------- target


def log_target(darkness: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Target of the linear problem: t = -log(max(1 - d, eps)), flat float64 (d = target darkness)."""
    b = 1.0 - np.asarray(darkness, dtype=np.float64).ravel()
    return -np.log(np.maximum(b, float(eps)))


def matrix_for_config(cfg, target, pairs: np.ndarray | None = None) -> LineMatrix:  # noqa: ANN001
    """Candidate lines + line matrix for a GeneratorConfig and its preprocessed Target (same pin
    placement as the greedy solver)."""
    from stringart.generator.preprocess import PIN_MARGIN_PX
    from stringart.geometry.pins import pin_positions_for_image

    res = target.resolution
    if res != cfg.resolution:
        raise ValueError(f"target resolution {res} != cfg.resolution {cfg.resolution}")
    xy = pin_positions_for_image(cfg.num_pins, res, cfg.board.pin_numbering, PIN_MARGIN_PX)
    if pairs is None:
        pairs = candidate_pairs(cfg.num_pins, cfg.min_distance, cfg.linear.max_candidates, cfg.seed)
    return build_line_matrix(xy, pairs, res, cfg.thread_opacity, cfg.linear.memory_limit_mb)


__all__ = [
    "LineMatrix",
    "RelaxedResult",
    "lipschitz",
    "lsmr_baseline",
    "objective",
    "solve_relaxed",
    "build_line_matrix",
    "candidate_pairs",
    "estimate_bytes",
    "estimate_nnz",
    "log_target",
    "matrix_for_config",
]
