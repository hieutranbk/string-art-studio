"""One continuous thread from a set of lines (task 5.4). Spec: docs/09 §A.2.4.

A set of lines x (from `refine.py`) is a multigraph on the pins. It can be strung as one thread
iff it is connected and has at most 2 odd-degree pins (an Euler path). Otherwise we add **bridge
lines**: real chords on the board (no rim arcs, docs/09 §E.1), each costing its exact error change
on the current canvas. Then Hierholzer's algorithm walks every line exactly once.

Bridge planning, repeated until connected with <= 2 odd pins:
- **match:** pair odd pins greedily by cost until 2 are left (each bridge fixes 2 odd pins); a
  leftover pair with no allowed direct chord (close on the ring) is re-paired with an already
  matched pair (2-opt, same bridge count), and only if that fails goes through a third pin;
- **join:** while several components remain, add the cheapest chord from an odd pin (any pin when
  there is none) to a pin of another component: the odd count is unchanged (or becomes 2).
Hence bridges <= odd / 2 + components (+1 per third-pin detour, never needed in practice).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from stringart.generator.linear import LineMatrix
from stringart.generator.refine import _Canvas

PairCost = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (u, v) -> cost, inf = not allowed
Edges = np.ndarray  # (E, 2) int pin pairs, one row per strung line


# ---------------------------------------------------------------- graph helpers


def degrees(num_pins: int, edges: Edges) -> np.ndarray:
    """Degree of every pin (a line i-j counts once for i and once for j)."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return np.bincount(e.ravel(), minlength=num_pins)


def components(num_pins: int, edges: Edges) -> np.ndarray:
    """Component label per pin (union-find); pins without lines get label -1."""
    parent = np.arange(num_pins)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    for u, v in e:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[max(ru, rv)] = min(ru, rv)
    labels = np.array([find(i) for i in range(num_pins)])
    labels[degrees(num_pins, e) == 0] = -1
    return labels


def hierholzer(num_pins: int, edges: Edges, start: int | None = None) -> list[int]:
    """Pin sequence walking every edge exactly once (Euler path / circuit of a multigraph).

    Raises ValueError when the edges are not connected or have more than 2 odd-degree pins.
    `start` is used when it is a valid start (an odd pin when there are two)."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(e) == 0:
        return [] if start is None else [int(start)]
    deg = degrees(num_pins, e)
    odd = np.flatnonzero(deg % 2 == 1)
    labels = components(num_pins, e)
    if len(np.unique(labels[labels >= 0])) > 1:
        raise ValueError("lines are not connected")
    if len(odd) > 2:
        raise ValueError(f"{len(odd)} odd-degree pins: no Euler path")
    if len(odd) == 2:
        s = int(start) if start is not None and int(start) in odd else int(odd[0])
    else:
        s = int(start) if start is not None and deg[int(start)] > 0 else int(e[0, 0])
    adj: list[list[int]] = [[] for _ in range(num_pins)]
    for k, (u, v) in enumerate(e):
        adj[int(u)].append(k)
        adj[int(v)].append(k)
    used = np.zeros(len(e), dtype=bool)
    ptr = [0] * num_pins
    stack, path = [s], []
    while stack:
        u = stack[-1]
        a = adj[u]
        while ptr[u] < len(a) and used[a[ptr[u]]]:
            ptr[u] += 1
        if ptr[u] == len(a):
            path.append(stack.pop())
        else:
            k = a[ptr[u]]
            used[k] = True
            stack.append(int(e[k, 1] if e[k, 0] == u else e[k, 0]))
    path.reverse()
    return path


# ---------------------------------------------------------------- bridge planning


def _match(odd: np.ndarray, cost: PairCost, num_pins: int) -> list[tuple[int, int]]:
    """Greedy min-cost pairing of odd pins until 2 are left; detours for unpairable leftovers."""
    iu, iv = np.triu_indices(len(odd), k=1)
    u, v = odd[iu], odd[iv]
    c = cost(u, v)
    out: list[tuple[int, int]] = []
    free = np.ones(num_pins, dtype=bool)
    left = len(odd)
    for k in np.argsort(c, kind="stable"):
        if left <= 2 or not np.isfinite(c[k]):
            break
        a, b = int(u[k]), int(v[k])
        if free[a] and free[b]:
            free[a] = free[b] = False
            out.append((a, b))
            left -= 2
    rest = [int(p) for p in odd if free[p]]
    while len(rest) > 2 and out:
        # leftovers are mutually forbidden (all close on the ring): re-pair them with a matched pair
        # (a, b) + (c, d) -> (a, c) + (b, d) or (a, d) + (b, c), cheapest allowed option
        a, b = rest[-1], rest[-2]
        mc = np.asarray([p[0] for p in out]), np.asarray([p[1] for p in out])
        fa, fb = np.full(len(out), a), np.full(len(out), b)
        opt1 = cost(fa, mc[0]) + cost(fb, mc[1])
        opt2 = cost(fa, mc[1]) + cost(fb, mc[0])
        best = np.minimum(opt1, opt2)
        k = int(np.argmin(best))
        if not np.isfinite(best[k]):
            break
        c, d = (int(mc[0][k]), int(mc[1][k])) if opt1[k] <= opt2[k] else (int(mc[1][k]), int(mc[0][k]))
        out[k] = (a, c)
        out.append((b, d))
        del rest[-2:]
    pins = np.arange(num_pins)
    while len(rest) > 2:  # still unpairable: go through a third pin
        a, b = rest.pop(), rest.pop()
        via = cost(np.full(num_pins, a), pins) + cost(pins, np.full(num_pins, b))
        w = int(np.argmin(via))
        if not np.isfinite(via[w]):
            raise ValueError(f"pins {a} and {b} cannot be bridged")
        out += [(a, w), (w, b)]
    return out


def _join(edges: Edges, num_pins: int, cost: PairCost) -> tuple[int, int]:
    """Cheapest chord linking two components, from an odd pin when there is one."""
    deg = degrees(num_pins, edges)
    lab = components(num_pins, edges)
    active = np.flatnonzero(deg > 0)
    odd = np.flatnonzero(deg % 2 == 1)
    src = odd if len(odd) else active
    u = np.repeat(src, len(active))
    v = np.tile(active, len(src))
    ok = lab[u] != lab[v]
    u, v = u[ok], v[ok]
    c = cost(u, v)
    k = int(np.argmin(c))
    if not np.isfinite(c[k]):
        raise ValueError("components cannot be joined by an allowed chord")
    return int(u[k]), int(v[k])


def plan_bridges(num_pins: int, edges: Edges, cost: PairCost, on_bridge=None) -> list[tuple[int, int]]:  # noqa: ANN001
    """Bridge lines that make `edges` connected with <= 2 odd pins (see module docstring).

    `cost(u, v)` gives the cost of each candidate chord (inf = forbidden); it is called again after
    bridges were added, so it may depend on the current canvas. `on_bridge(u, v)` is called for
    every chosen bridge (e.g. to update that canvas)."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    bridges: list[tuple[int, int]] = []

    def add(new: list[tuple[int, int]]) -> None:
        nonlocal e
        for a, b in new:
            bridges.append((a, b))
            if on_bridge is not None:
                on_bridge(a, b)
        e = np.concatenate([e, np.asarray(new, dtype=np.int64).reshape(-1, 2)])

    while len(e):
        odd = np.flatnonzero(degrees(num_pins, e) % 2 == 1)
        if len(odd) > 2:
            add(_match(odd, cost, num_pins))
            continue
        lab = components(num_pins, e)
        if len(np.unique(lab[lab >= 0])) <= 1:
            break
        add([_join(e, num_pins, cost)])
    return bridges


# ---------------------------------------------------------------- on a line matrix


@dataclass
class EulerResult:
    """One-thread pin sequence for a line set, plus the bridge lines it needed."""

    sequence: list[int]  # 0-based pins, lines = len - 1
    x: np.ndarray  # int64 counts per candidate line, bridges included
    bridges: list[tuple[int, int]] = field(default_factory=list)
    odd_before: int = 0
    components_before: int = 0
    error_before: float = 0.0
    error_after: float = 0.0
    elapsed_s: float = 0.0

    @property
    def num_lines(self) -> int:
        """Number of strung lines (bridges included)."""
        return max(len(self.sequence) - 1, 0)


def edges_of(lm: LineMatrix, x: np.ndarray) -> Edges:
    """Edge list (one row per strung copy) of line counts x."""
    cnt = np.rint(np.asarray(x)).astype(np.int64)
    return np.repeat(lm.pairs.astype(np.int64), cnt, axis=0)


def euler_path(
    lm: LineMatrix,
    x: np.ndarray,
    darkness: np.ndarray,
    weights: np.ndarray,
    start_pin: int | None = None,
) -> EulerResult:
    """Make lines x one continuous thread: bridge lines chosen by their exact error change on the
    current canvas (candidate lines only, so `min_distance` holds), then Hierholzer."""
    t0 = time.perf_counter()
    n = lm.num_pins
    canvas = _Canvas(lm, x, darkness, weights)
    lut = np.full(n * n, -1, dtype=np.int64)
    cols = np.arange(lm.num_lines)
    p = lm.pairs.astype(np.int64)
    lut[p[:, 0] * n + p[:, 1]] = cols
    lut[p[:, 1] * n + p[:, 0]] = cols

    def cost(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        col = lut[np.asarray(u, dtype=np.int64) * n + np.asarray(v, dtype=np.int64)]
        out = np.full(col.shape, np.inf)
        ok = col >= 0
        out[ok] = canvas.deltas(col[ok], 1.0)
        return out

    def on_bridge(a: int, b: int) -> None:
        col = int(lut[a * n + b])
        canvas.apply(col, 1.0, canvas.delta(col, 1.0))

    edges = edges_of(lm, canvas.x)
    deg = degrees(n, edges)
    lab = components(n, edges)
    res = EulerResult(
        sequence=[],
        x=canvas.x,
        odd_before=int(np.sum(deg % 2 == 1)),
        components_before=len(np.unique(lab[lab >= 0])),
        error_before=canvas.error,
    )
    res.bridges = plan_bridges(n, edges, cost, on_bridge)
    all_edges = np.concatenate([edges, np.asarray(res.bridges, dtype=np.int64).reshape(-1, 2)])
    res.sequence = hierholzer(n, all_edges, start_pin)
    res.x = canvas.x
    res.error_after = canvas.full_error()
    res.elapsed_s = time.perf_counter() - t0
    return res


__all__ = [
    "EulerResult",
    "components",
    "degrees",
    "edges_of",
    "euler_path",
    "hierholzer",
    "plan_bridges",
]
