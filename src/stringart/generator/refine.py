"""Binarization and local search on the exact multiplicative model (task 5.3). Spec: docs/09 §A.2.3.

Works on a set of lines x (integer counts per candidate column of a `LineMatrix`), not on a pin
path: the path is rebuilt later by `euler.py` (task 5.4). Usable for both solvers:

- generator v2: `binarize` the relaxed solution (best prefix of the lines sorted by x), then `refine`;
- greedy v1: `refine_sequence` turns the greedy path into counts and refines them.

Objective: the greedy one, E = sum_i w_i (d_i - D_i)^2 with D = 1 - B, B = exp(-A'x) (same darkness
model as the renderer). Every move (add / drop / swap) is applied only after its exact error change
was recomputed on the current canvas and found negative, so E never increases.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numba import njit, prange

from stringart.generator.linear import LineMatrix

StopReason = Literal["converged", "max_rounds", "time_budget"]
RoundFn = Callable[[int, float], None]


# ---------------------------------------------------------------- kernels


@njit(cache=True)
def _delta(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    col: int,
    sign: float,
    bright: np.ndarray,
    dark: np.ndarray,
    wt: np.ndarray,
) -> float:
    """Exact error change when line `col` is added (sign +1) or removed (sign -1); < 0 = better."""
    s = 0.0
    for t in range(indptr[col], indptr[col + 1]):
        p = indices[t]
        w = wt[p]
        if w == 0.0:
            continue
        b = bright[p]
        e = dark[p] - 1.0 + b
        e2 = dark[p] - 1.0 + b * math.exp(-sign * data[t])
        s += w * (e2 * e2 - e * e)
    return s


@njit(cache=True, parallel=True)
def _deltas(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    cols: np.ndarray,
    sign: float,
    bright: np.ndarray,
    dark: np.ndarray,
    wt: np.ndarray,
    out: np.ndarray,
) -> None:
    for k in prange(cols.shape[0]):
        out[k] = _delta(indptr, indices, data, cols[k], sign, bright, dark, wt)


@njit(cache=True)
def _apply(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    col: int,
    sign: float,
    logd: np.ndarray,
    bright: np.ndarray,
) -> None:
    """Add (sign +1) or remove (sign -1) one copy of line `col`: logd = A'x, bright = exp(-logd)."""
    for t in range(indptr[col], indptr[col + 1]):
        p = indices[t]
        logd[p] += sign * data[t]
        bright[p] = math.exp(-logd[p])


@njit(cache=True)
def _prefix_errors(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    order: np.ndarray,
    logd: np.ndarray,
    bright: np.ndarray,
    dark: np.ndarray,
    wt: np.ndarray,
    e0: float,
) -> np.ndarray:
    """Error after adding the lines of `order` one by one (entry k = error with k lines)."""
    out = np.empty(order.shape[0] + 1, dtype=np.float64)
    out[0] = e0
    e = e0
    for k in range(order.shape[0]):
        c = order[k]
        e += _delta(indptr, indices, data, c, 1.0, bright, dark, wt)
        _apply(indptr, indices, data, c, 1.0, logd, bright)
        out[k + 1] = e
    return out


# ---------------------------------------------------------------- state


class _Canvas:
    """Current lines x and canvas (A'x, B) on the line matrix, with exact incremental updates."""

    def __init__(self, lm: LineMatrix, x: np.ndarray, darkness: np.ndarray, weights: np.ndarray) -> None:
        m = lm.matrix
        self.indptr, self.indices, self.data = m.indptr, m.indices, m.data
        n = lm.resolution * lm.resolution
        self.dark = np.ascontiguousarray(darkness, dtype=np.float64).ravel()
        self.wt = np.ascontiguousarray(weights, dtype=np.float64).ravel()
        if self.dark.size != n or self.wt.size != n:
            raise ValueError(f"darkness / weights must have {n} pixels")
        self.x = np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)
        if self.x.shape != (lm.num_lines,) or np.any(self.x < 0):
            raise ValueError("x must be non-negative counts, one per candidate line")
        self.logd = lm.log_darkness(self.x)
        self.bright = np.exp(-self.logd)
        self.error = self.full_error()

    def full_error(self) -> float:
        r = self.dark - 1.0 + self.bright
        return float(np.sum(self.wt * r * r))

    def deltas(self, cols: np.ndarray, sign: float) -> np.ndarray:
        out = np.empty(cols.size, dtype=np.float64)
        if cols.size:
            _deltas(self.indptr, self.indices, self.data, cols, sign, self.bright, self.dark, self.wt, out)
        return out

    def delta(self, col: int, sign: float) -> float:
        return float(_delta(self.indptr, self.indices, self.data, col, sign, self.bright, self.dark, self.wt))

    def apply(self, col: int, sign: float, delta: float) -> None:
        _apply(self.indptr, self.indices, self.data, col, sign, self.logd, self.bright)
        self.x[col] += int(sign)
        self.error += delta


# ---------------------------------------------------------------- public API


def line_error(lm: LineMatrix, x: np.ndarray, darkness: np.ndarray, weights: np.ndarray) -> float:
    """Weighted error sum w (d - (1 - B))^2 of lines x (same as `greedy.weighted_error`)."""
    b = lm.brightness(x).ravel()
    r = np.asarray(darkness, dtype=np.float64).ravel() - 1.0 + b
    return float(np.sum(np.asarray(weights, dtype=np.float64).ravel() * r * r))


def binarize(
    lm: LineMatrix, x_relaxed: np.ndarray, darkness: np.ndarray, weights: np.ndarray, max_lines: int
) -> np.ndarray:
    """0/1 lines from a relaxed solution: the best prefix (K <= max_lines) of the lines sorted by x.

    The error of every prefix is computed exactly on the multiplicative model in one pass, so this
    is top-K with K chosen on the error curve. Ties in x keep column order (stable sort)."""
    xr = np.asarray(x_relaxed, dtype=np.float64)
    order = np.argsort(-xr, kind="stable")
    order = order[xr[order] > 0][: int(max_lines)].astype(np.int64)
    canvas = _Canvas(lm, np.zeros(lm.num_lines), darkness, weights)
    errs = _prefix_errors(
        canvas.indptr,
        canvas.indices,
        canvas.data,
        order,
        canvas.logd,
        canvas.bright,
        canvas.dark,
        canvas.wt,
        canvas.error,
    )
    k = int(np.argmin(errs))
    x = np.zeros(lm.num_lines, dtype=np.int64)
    x[order[:k]] = 1
    return x


@dataclass
class RefineResult:
    """Refined lines and the error after each round (entry 0 = input error)."""

    x: np.ndarray  # int64 counts per candidate line
    errors: list[float] = field(default_factory=list)
    added: int = 0
    removed: int = 0
    swapped: int = 0
    rounds: int = 0
    elapsed_s: float = 0.0
    stop_reason: StopReason = "converged"

    @property
    def num_lines(self) -> int:
        """Number of strung lines."""
        return int(self.x.sum())


def refine(
    lm: LineMatrix,
    x0: np.ndarray,
    darkness: np.ndarray,
    weights: np.ndarray,
    max_lines: int,
    upper: int = 1,
    max_rounds: int = 20,
    time_budget_s: float = 60.0,
    swap_candidates: int = 2000,
    swap_pool: int = 64,
    callback: RoundFn | None = None,
) -> RefineResult:
    """Local search on lines x0: rounds of drop / add / swap moves until no move improves.

    - drop: remove lines whose removal lowers the error;
    - add: while fewer than `max_lines` lines, add lines that lower the error (at most `upper`
      copies of a line; counts already above `upper` in x0 are kept but never increased);
    - swap: try the `swap_candidates` best additions; add one, then remove the best of the
      `swap_pool` lines that were most removable at the start of the round, keep the pair only if
      the error drops (keeps the line count).

    Candidates are ranked by gains computed in parallel on the current canvas, then each move is
    re-evaluated exactly before it is applied, so the error is non-increasing. `callback(round,
    error)` after each round. Stops when a round changes nothing, after `max_rounds`, or once
    `time_budget_s` is spent (checked between moves)."""
    t0 = time.perf_counter()
    c = _Canvas(lm, x0, darkness, weights)
    if c.x.sum() > max_lines:
        raise ValueError(f"x0 has {int(c.x.sum())} lines > max_lines {max_lines}")
    res = RefineResult(x=c.x, errors=[c.error])
    eps = 1e-12 * max(c.error, 1e-30)  # ignore float noise
    cols_all = np.arange(lm.num_lines, dtype=np.int64)
    stop: StopReason = "max_rounds"

    def out_of_time() -> bool:
        return time.perf_counter() - t0 > time_budget_s

    for rnd in range(max_rounds):
        if out_of_time():
            stop = "time_budget"
            break
        moves = 0

        # drop pass
        sel = cols_all[c.x > 0]
        d = c.deltas(sel, -1.0)
        for k in np.argsort(d, kind="stable"):
            if d[k] >= -eps or out_of_time():
                break
            col = int(sel[k])
            dk = c.delta(col, -1.0)
            if dk < -eps:
                c.apply(col, -1.0, dk)
                res.removed += 1
                moves += 1

        # add pass
        free = cols_all[c.x < upper]
        d = c.deltas(free, 1.0)
        order = np.argsort(d, kind="stable")
        for k in order:
            if d[k] >= -eps or c.x.sum() >= max_lines or out_of_time():
                break
            col = int(free[k])
            dk = c.delta(col, 1.0)
            if dk < -eps:
                c.apply(col, 1.0, dk)
                res.added += 1
                moves += 1

        # swap pass (line count kept): removal gains ranked once per round, the `swap_pool` most
        # removable lines re-evaluated exactly after each tentative addition
        if c.x.sum() > 0:
            free = cols_all[c.x < upper]
            d = c.deltas(free, 1.0)
            order = np.argsort(d, kind="stable")[: int(swap_candidates)]
            sel = cols_all[c.x > 0]
            pool = sel[np.argsort(c.deltas(sel, -1.0), kind="stable")]
            for k in order:
                if d[k] >= -eps or out_of_time():
                    break
                a = int(free[k])
                da = c.delta(a, 1.0)
                if da >= -eps:
                    continue
                live = pool[c.x[pool] > 0]
                live = live[live != a][: int(swap_pool)]
                if live.size == 0:
                    break
                c.apply(a, 1.0, da)
                dr = c.deltas(live, -1.0)
                j = int(np.argmin(dr))
                if da + dr[j] < -eps:
                    c.apply(int(live[j]), -1.0, float(dr[j]))
                    res.swapped += 1
                    moves += 1
                else:
                    c.apply(a, -1.0, -da)

        c.error = c.full_error()  # resync the running sum (float drift only)
        res.errors.append(c.error)
        res.rounds = rnd + 1
        if callback is not None:
            callback(rnd + 1, c.error)
        if moves == 0:
            stop = "converged"
            break

    res.x = c.x
    res.elapsed_s = time.perf_counter() - t0
    res.stop_reason = stop
    return res


def trim(
    lm: LineMatrix, x: np.ndarray, darkness: np.ndarray, weights: np.ndarray, max_lines: int
) -> np.ndarray:
    """Remove the least harmful lines one at a time (exact error change, recomputed after every
    removal) until at most `max_lines` remain. Returns new counts; x is left unchanged."""
    c = _Canvas(lm, x, darkness, weights)
    cols_all = np.arange(lm.num_lines, dtype=np.int64)
    while c.x.sum() > max(int(max_lines), 0):
        sel = cols_all[c.x > 0]
        d = c.deltas(sel, -1.0)
        k = int(np.argmin(d))
        c.apply(int(sel[k]), -1.0, float(d[k]))
    return c.x


def refine_sequence(
    lm: LineMatrix,
    sequence: np.ndarray,
    darkness: np.ndarray,
    weights: np.ndarray,
    max_lines: int | None = None,
    **kwargs: object,
) -> RefineResult:
    """Refine the lines of a 0-based pin path (e.g. greedy v1 output); the line budget defaults to
    the path's own line count. The result is a line set; `euler.py` rebuilds a path."""
    x0 = lm.counts_from_sequence(np.asarray(sequence))
    budget = int(x0.sum()) if max_lines is None else int(max_lines)
    upper = max(1, int(x0.max(initial=0)))
    kw: dict = {"upper": upper, **kwargs}
    return refine(lm, x0, darkness, weights, budget, **kw)


__all__ = ["RefineResult", "binarize", "line_error", "refine", "refine_sequence", "trim"]
