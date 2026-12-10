"""Greedy solver (numba). Spec: docs/03 §4. Roadmap task 1.5.

Outer loop in Python (candidate filtering, sampling, progress); the gain of every candidate
chord is evaluated in a parallel numba kernel, rasterizing chords on the fly (docs/03 §4.1).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit, prange

from stringart.config import GeneratorConfig
from stringart.generator.darkness import apply_coverage, thread_cover
from stringart.generator.preprocess import PIN_MARGIN_PX, Target
from stringart.geometry.lines import chord, max_line_pixels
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


@njit(cache=True, parallel=True)
def _evaluate(
    pins_xy: np.ndarray,
    current: int,
    cands: np.ndarray,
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
        n = chord(pins_xy, current, cands[k], resolution, buf_idx[k], buf_cov[k])
        out[k] = line_gain(brightness, darkness, weight, buf_idx[k], buf_cov[k], n, alpha, mean_mode)


@njit(cache=True)
def _apply(
    pins_xy: np.ndarray,
    i: int,
    j: int,
    resolution: int,
    brightness: np.ndarray,
    alpha: float,
    buf_idx: np.ndarray,
    buf_cov: np.ndarray,
) -> None:
    n = chord(pins_xy, i, j, resolution, buf_idx, buf_cov)
    apply_coverage(brightness, buf_idx, buf_cov, n, alpha)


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

    m = max_line_pixels(res)
    buf_idx = np.empty((n_pins, m), dtype=np.int64)
    buf_cov = np.empty((n_pins, m), dtype=np.float32)
    gains_buf = np.empty(n_pins, dtype=np.float64)

    pins = np.arange(n_pins)
    used = np.zeros((n_pins, n_pins), dtype=bool)
    window = history_window(cfg)
    last_left = np.full(n_pins, -(10**9), dtype=np.int64)  # step at which we last left each pin

    current = cfg.start_pin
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
            current,
            cands,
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

        _apply(pins_xy, current, best_j, res, brightness, alpha, buf_idx[0], buf_cov[0])
        used[current, best_j] = used[best_j, current] = True
        last_left[current] = step
        sequence.append(best_j)
        gains.append(best_gain)
        if best_gain > 0.0:
            last_good = len(gains)
        current = best_j
        if progress is not None and (step + 1) % progress_every == 0:
            progress(step + 1, cfg.max_lines)
        if snapshot is not None and (step + 1) % snapshot_every == 0:
            snapshot(list(sequence))

    if stop == "no_gain" and last_good < len(gains):
        # drop trailing non-improving lines and rebuild the canvas from the kept prefix
        sequence = sequence[: last_good + 1]
        gains = gains[:last_good]
        brightness = np.ones(res * res, dtype=np.float64)
        for a, b in zip(sequence[:-1], sequence[1:], strict=True):
            _apply(pins_xy, a, b, res, brightness, alpha, buf_idx[0], buf_cov[0])

    if progress is not None:
        progress(len(gains), cfg.max_lines)
    return GreedyResult(
        sequence=sequence,
        gains=np.asarray(gains, dtype=np.float64),
        brightness=brightness.reshape(res, res),
        elapsed_s=time.perf_counter() - t0,
        stop_reason=stop,
    )
