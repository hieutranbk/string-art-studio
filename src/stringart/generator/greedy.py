"""Greedy solver (numba). Spec: docs/03 §4. Roadmap task 1.5.

Outer loop in Python (candidate filtering, sampling, progress); the gain of every candidate
chord is evaluated in a parallel numba kernel, rasterizing chords on the fly (docs/03 §4.1).

With `pin_contact: tangent` (docs/03 §3.1) a line leaves the current nail from its flank (known from
the previous and the candidate pin) and is evaluated up to the centre of the candidate pin; once the
next pin is chosen, the arrival end of the previous line is moved to the right flank.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit, prange

from stringart.config import GeneratorConfig
from stringart.generator.darkness import apply_coverage, render_brightness, thread_cover
from stringart.generator.preprocess import PIN_MARGIN_PX, Target
from stringart.geometry.lines import COV_MAX, max_line_pixels, perp_unit, unit, wu_line
from stringart.geometry.pins import pin_positions_for_image

StopReason = Literal["max_lines", "no_gain", "no_candidates"]
ProgressFn = Callable[[int, int], None]
SnapshotFn = Callable[[list[int]], None]


@dataclass(frozen=True)
class GreedyResult:
    """Solver output. `sequence` is 0-based and includes the start pin (lines = len - 1)."""

    sequence: list[int]
    gains: np.ndarray  # float64, selection score of each kept line (sum: error drop; mean: per px length)
    brightness: np.ndarray  # (R, R) float64 linear canvas brightness B
    elapsed_s: float
    stop_reason: StopReason

    @property
    def num_lines(self) -> int:
        """Number of strung chords."""
        return len(self.sequence) - 1


@njit(cache=True)
def line_gain(
    brightness: np.ndarray,
    darkness: np.ndarray,
    weight: np.ndarray,
    idx: np.ndarray,
    cov: np.ndarray,
    n: int,
    alpha: float,
    mean_mode: bool,
) -> float:
    """gain = sum w * delta * (2r - delta), delta = B * min(alpha c, 1), r = d - (1 - B) (docs/03 §4.2)."""
    g = 0.0
    length = 0.0
    for t in range(n):
        p = idx[t]
        b = brightness[p]
        delta = b * thread_cover(alpha, cov[t])
        r = darkness[p] - (1.0 - b)
        g += weight[p] * delta * (2.0 * r - delta)
        length += cov[t]
    if mean_mode:
        return g / length if length > 0.0 else 0.0
    return g


@njit(cache=True)
def departure(pins_xy: np.ndarray, prev: int, current: int, nxt: int, radius: float) -> tuple[float, float]:
    """Point where the line current -> nxt leaves the nail `current` (after prev -> current): offset by
    `radius` away from the incoming direction (same rule as `geometry.lines.tangent_endpoints`)."""
    cx, cy = pins_xy[current, 0], pins_xy[current, 1]
    if prev < 0 or radius <= 0.0:
        return cx, cy
    ix, iy = unit(pins_xy[prev, 0], pins_xy[prev, 1], cx, cy)
    ox, oy = unit(cx, cy, pins_xy[nxt, 0], pins_xy[nxt, 1])
    px, py = perp_unit(ox, oy, -ix, -iy)
    return cx - radius * px, cy - radius * py


@njit(cache=True)
def arrival(pins_xy: np.ndarray, prev: int, current: int, nxt: int, radius: float) -> tuple[float, float]:
    """Point where the line prev -> current touches the nail `current` once nxt is known."""
    cx, cy = pins_xy[current, 0], pins_xy[current, 1]
    if radius <= 0.0:
        return cx, cy
    ix, iy = unit(pins_xy[prev, 0], pins_xy[prev, 1], cx, cy)
    ox, oy = unit(cx, cy, pins_xy[nxt, 0], pins_xy[nxt, 1])
    px, py = perp_unit(ix, iy, ox, oy)
    return cx - radius * px, cy - radius * py


@njit(cache=True)
def segment(
    pins_xy: np.ndarray,
    i: int,
    j: int,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    resolution: int,
    out_idx: np.ndarray,
    out_cov: np.ndarray,
) -> int:
    """Rasterize the line i -> j with ends a (at i) and b (at j), lower pin index first like `chord`."""
    if i > j:
        return wu_line(bx, by, ax, ay, resolution, resolution, out_idx, out_cov)
    return wu_line(ax, ay, bx, by, resolution, resolution, out_idx, out_cov)


@njit(cache=True, parallel=True)
def _evaluate(
    pins_xy: np.ndarray,
    prev: int,
    current: int,
    cands: np.ndarray,
    radius: float,
    resolution: int,
    brightness: np.ndarray,
    darkness: np.ndarray,
    weight: np.ndarray,
    alpha: float,
    mean_mode: bool,
    buf_idx: np.ndarray,
    buf_cov: np.ndarray,
    out: np.ndarray,
) -> None:
    for k in prange(cands.shape[0]):
        j = cands[k]
        sx, sy = departure(pins_xy, prev, current, j, radius)
        n = segment(
            pins_xy, current, j, sx, sy, pins_xy[j, 0], pins_xy[j, 1], resolution, buf_idx[k], buf_cov[k]
        )
        out[k] = line_gain(brightness, darkness, weight, buf_idx[k], buf_cov[k], n, alpha, mean_mode)


@njit(cache=True)
def _apply(
    pins_xy: np.ndarray,
    i: int,
    j: int,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    resolution: int,
    brightness: np.ndarray,
    alpha: float,
    sign: float,
    buf_idx: np.ndarray,
    buf_cov: np.ndarray,
) -> None:
    """String (sign +1) or unstring (sign -1, exact inverse while alpha * c < 1) the line i -> j."""
    n = segment(pins_xy, i, j, ax, ay, bx, by, resolution, buf_idx, buf_cov)
    if sign > 0.0:
        apply_coverage(brightness, buf_idx, buf_cov, n, alpha)
    else:
        for t in range(n):
            brightness[buf_idx[t]] /= 1.0 - thread_cover(alpha, buf_cov[t])


def contact_radius(cfg: GeneratorConfig, size: int | None = None) -> float:
    """Nail radius (px) on a size x size render of the working grid (default: the grid itself)."""
    size = cfg.resolution if size is None else size
    return cfg.pin_radius_px(size / 2.0 - PIN_MARGIN_PX * size / cfg.resolution)


def history_window(cfg: GeneratorConfig) -> int:
    """Recent-pin window, shrunk for small N (docs/03 §4.4.1)."""
    return min(cfg.recent_pins_window, cfg.num_pins // 10)


def weighted_error(target: Target, brightness: np.ndarray) -> float:
    """Objective minimized by the solver: sum w * (d - D)^2 with D = 1 - B."""
    r = target.darkness.astype(np.float64) - (1.0 - brightness.reshape(target.darkness.shape))
    return float(np.sum(target.importance.astype(np.float64) * r * r))


def solve_greedy(
    target: Target,
    cfg: GeneratorConfig,
    progress: ProgressFn | None = None,
    progress_every: int = 100,
    snapshot: SnapshotFn | None = None,
    snapshot_every: int = 250,
) -> GreedyResult:
    """Greedy pin sequence for `target` (docs/03 §4.3).

    `snapshot(sequence)` receives a copy of the partial 0-based sequence every `snapshot_every` lines
    (live preview in the UI, task 4.1).

    When stopping on `patience`, the trailing non-improving lines are dropped (they all
    increased the error), so the returned sequence always ends on an improving line.
    """
    if target.resolution != cfg.resolution:
        raise ValueError(f"target resolution {target.resolution} != cfg.resolution {cfg.resolution}")

    t0 = time.perf_counter()
    n_pins, res = cfg.num_pins, cfg.resolution
    alpha = cfg.thread_opacity
    mean_mode = cfg.score_mode == "mean"
    # two_phase (docs/03 §4.4.2): sum until split * max_lines, then mean
    phase_switch = int(round(cfg.two_phase_split * cfg.max_lines)) if cfg.score_mode == "two_phase" else -1
    rng = np.random.default_rng(cfg.seed)

    pins_xy = np.ascontiguousarray(
        pin_positions_for_image(n_pins, res, cfg.board.pin_numbering, PIN_MARGIN_PX), dtype=np.float64
    )
    darkness = np.ascontiguousarray(target.darkness, dtype=np.float64).ravel()
    weight = np.ascontiguousarray(target.importance, dtype=np.float64).ravel()
    brightness = np.ones(res * res, dtype=np.float64)

    radius = contact_radius(cfg)
    # moving the arrival end needs unstringing, exact only while alpha * c < 1
    fix_arrival = radius > 0.0 and alpha * COV_MAX < 1.0
    m = max_line_pixels(res)
    buf_idx = np.empty((n_pins, m), dtype=np.int64)
    buf_cov = np.empty((n_pins, m), dtype=np.float32)
    gains_buf = np.empty(n_pins, dtype=np.float64)

    pins = np.arange(n_pins)
    used = np.zeros((n_pins, n_pins), dtype=bool)
    window = history_window(cfg)
    last_left = np.full(n_pins, -(10**9), dtype=np.int64)  # step at which we last left each pin

    current = cfg.start_pin
    prev = -1  # pin before `current` (-1 at the start)
    start_xy = (0.0, 0.0)  # where the last strung line left its start pin
    sequence = [current]
    gains: list[float] = []
    last_good = 0  # number of lines up to and including the last positive-gain line
    no_gain = 0
    stop: StopReason = "max_lines"

    for step in range(cfg.max_lines):
        if step == phase_switch:
            mean_mode = True
            no_gain = 0  # scores change scale; restart the patience window
        d = np.abs(pins - current)
        ring = np.minimum(d, n_pins - d)
        # history = pins left during the last `window` steps (deque(maxlen=window) in docs/03 §4.3)
        ok = (ring >= cfg.min_distance) & ~used[current] & (last_left < step - window)
        cands = pins[ok]
        if cands.size == 0:
            stop = "no_candidates"
            break
        if 0 < cfg.random_sample < cands.size:
            cands = np.sort(rng.choice(cands, size=cfg.random_sample, replace=False))

        out = gains_buf[: cands.size]
        _evaluate(
            pins_xy,
            prev,
            current,
            cands,
            radius,
            res,
            brightness,
            darkness,
            weight,
            alpha,
            mean_mode,
            buf_idx,
            buf_cov,
            out,
        )
        k = int(np.argmax(out))
        best_j, best_gain = int(cands[k]), float(out[k])

        if best_gain <= 0.0:
            no_gain += 1
            if cfg.stop_when_no_gain and no_gain >= cfg.patience:
                stop = "no_gain"
                break
        else:
            no_gain = 0

        cx, cy = pins_xy[current]
        if fix_arrival and prev >= 0:
            # the previous line now knows its arrival flank on `current`
            ax, ay = arrival(pins_xy, prev, current, best_j, radius)
            sx, sy = start_xy
            bi, bc = buf_idx[0], buf_cov[0]
            _apply(pins_xy, prev, current, sx, sy, cx, cy, res, brightness, alpha, -1.0, bi, bc)
            _apply(pins_xy, prev, current, sx, sy, ax, ay, res, brightness, alpha, 1.0, bi, bc)
        start_xy = departure(pins_xy, prev, current, best_j, radius)
        bx, by = pins_xy[best_j]
        _apply(
            pins_xy, current, best_j, *start_xy, bx, by, res, brightness, alpha, 1.0, buf_idx[0], buf_cov[0]
        )
        used[current, best_j] = used[best_j, current] = True
        last_left[current] = step
        sequence.append(best_j)
        gains.append(best_gain)
        if best_gain > 0.0:
            last_good = len(gains)
        prev, current = current, best_j
        if progress is not None and (step + 1) % progress_every == 0:
            progress(step + 1, cfg.max_lines)
        if snapshot is not None and (step + 1) % snapshot_every == 0:
            snapshot(list(sequence))

    if stop == "no_gain" and last_good < len(gains):
        # drop trailing non-improving lines (the canvas is rebuilt below)
        sequence = sequence[: last_good + 1]
        gains = gains[:last_good]
    # exact canvas of the final path (the last arrival end and float drift of the incremental updates)
    brightness = render_brightness(pins_xy, sequence, res, alpha, radius).ravel()

    if progress is not None:
        progress(len(gains), cfg.max_lines)
    return GreedyResult(
        sequence=sequence,
        gains=np.asarray(gains, dtype=np.float64),
        brightness=brightness.reshape(res, res),
        elapsed_s=time.perf_counter() - t0,
        stop_reason=stop,
    )
