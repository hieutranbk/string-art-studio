"""Multicolor greedy solver (task 5.14). Spec: docs/03 §3.4, docs/09 §C.2.

Joint greedy over (line, colour) on the colour-filter model (`darkness`, docs/03 §3.2):
- objective E = sum_x w(x) sum_ch (T_ch(x) - T*_ch(x))^2 on linear transmission, w = the shared
  importance map (faces, removed / light background ~0, tone weight), T* = `filter_target`;
  for one black thread it is the greedy v1 objective;
- gain of a line of colour k at pixel x: delta_ch = T_ch * min(alpha c, 1) * s_k,ch,
  gain = sum w * sum_ch delta_ch * (2 (T_ch - T*_ch) - delta_ch);
- every colour is one continuous thread: it keeps its own current pin, recent-pin history and used
  pairs; each step evaluates the candidates of all colours (one parallel numba kernel) and strings
  the best (colour, pin);
- `pin_contact: tangent` as greedy v1 (docs/03 §3.1): departure flank known, arrival flank fixed
  when the colour's next pin is chosen; the final canvas is re-rendered exactly.

The order of the steps is kept (`steps`), for the stringing order / schema v2 (task 5.15).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from stringart.config import GeneratorConfig
from stringart.generator.darkness import (
    apply_filter_coverage,
    compose_filter_rgb,
    filter_strength,
    relative_luminance,
    render_transmission,
    thread_cover,
)
from stringart.generator.greedy import arrival, contact_radius, departure, history_window, segment
from stringart.generator.preprocess import PIN_MARGIN_PX, Target, filter_target, tone_weight_map
from stringart.geometry.lines import COV_MAX, max_line_pixels
from stringart.geometry.pins import pin_positions_for_image

ProgressFn = Callable[[int, int], None]


@dataclass(frozen=True)
class MulticolorResult:
    """Solver output. `sequences[k]` is the 0-based pin path of `colors[k]` (start pin included);
    `steps[i]` is the colour strung at step i (stringing order of the lines)."""

    colors: tuple[str, ...]
    sequences: tuple[list[int], ...]
    steps: np.ndarray  # int64 (num_lines,)
    gains: np.ndarray  # float64 (num_lines,)
    transmission: np.ndarray  # (3, R, R) float64, exact canvas of all threads
    elapsed_s: float
    stop_reason: str

    @property
    def num_lines(self) -> int:
        """Lines of all colours."""
        return int(len(self.steps))

    def lines_per_color(self) -> list[int]:
        """Number of lines of each colour."""
        return [len(s) - 1 for s in self.sequences]


@njit(cache=True)
def color_gain(
    trans: np.ndarray,
    tgt: np.ndarray,
    weight: np.ndarray,
    idx: np.ndarray,
    cov: np.ndarray,
    n: int,
    alpha: float,
    strength: np.ndarray,
) -> float:
    """Error drop of one line: sum_ch w_ch * delta (2 (T - T*) - delta), delta = T * a * s_ch;
    weight (3, R*R) per channel."""
    g = 0.0
    for t in range(n):
        p = idx[t]
        a = thread_cover(alpha, cov[t])
        for ch in range(3):
            w = weight[ch, p]
            if w == 0.0:
                continue
            b = trans[ch, p]
            d = b * a * strength[ch]
            g += w * d * (2.0 * (b - tgt[ch, p]) - d)
    return g


@njit(cache=True, parallel=True)
def _evaluate(
    pins_xy: np.ndarray,
    prevs: np.ndarray,
    currents: np.ndarray,
    cand_thread: np.ndarray,
    cand_pin: np.ndarray,
    strengths: np.ndarray,
    radius: float,
    resolution: int,
    trans: np.ndarray,
    tgt: np.ndarray,
    weight: np.ndarray,
    alpha: float,
    buf_idx: np.ndarray,
    buf_cov: np.ndarray,
    out: np.ndarray,
) -> None:
    for m in prange(cand_pin.shape[0]):
        k = cand_thread[m]
        j = cand_pin[m]
        cur = currents[k]
        sx, sy = departure(pins_xy, prevs[k], cur, j, radius)
        n = segment(pins_xy, cur, j, sx, sy, pins_xy[j, 0], pins_xy[j, 1], resolution, buf_idx[m], buf_cov[m])
        out[m] = color_gain(trans, tgt, weight, buf_idx[m], buf_cov[m], n, alpha, strengths[k])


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
    trans: np.ndarray,
    alpha: float,
    strength: np.ndarray,
    sign: float,
    buf_idx: np.ndarray,
    buf_cov: np.ndarray,
) -> None:
    """String (sign +1) or unstring (sign -1, exact while alpha * c * s < 1) a coloured line."""
    n = segment(pins_xy, i, j, ax, ay, bx, by, resolution, buf_idx, buf_cov)
    if sign > 0.0:
        apply_filter_coverage(trans, buf_idx, buf_cov, n, alpha, strength)
    else:
        for t in range(n):
            a = thread_cover(alpha, buf_cov[t])
            p = buf_idx[t]
            for ch in range(3):
                trans[ch, p] /= 1.0 - a * strength[ch]


def channel_weights(target: Target, cfg: GeneratorConfig, channel_tone: bool = False) -> np.ndarray:
    """Per-channel weight (3, R*R) float64. Default: the shared importance map in every channel (same
    faces / background / tone weighting as monochrome). `channel_tone`: its tone factor (computed on
    luminance, docs/03 §2) is replaced by the same factor per channel of the colour target (measured:
    face SSIM +0.001-0.01, dE00 +0.2, so off by default)."""
    w = np.asarray(target.importance, dtype=np.float64)
    exp = cfg.preprocess.tone_weight
    if not channel_tone or exp == 0.0:
        return np.ascontiguousarray(np.broadcast_to(w.ravel(), (3, w.size)))
    lum = tone_weight_map(target.darkness, target.mask, exp).astype(np.float64)
    base = np.where(lum > 0, w / np.maximum(lum, 1e-12), 0.0)
    tgt = filter_target(target, cfg.thread.background)
    rows = [base * tone_weight_map(1.0 - tgt[ch], target.mask, exp) for ch in range(3)]
    return np.ascontiguousarray(np.stack([r.ravel() for r in rows]))


def start_pins(cfg: GeneratorConfig, k: int) -> list[int]:
    """Start pin of each colour: start_pin, then evenly spread around the ring."""
    return [(cfg.start_pin + i * cfg.num_pins // k) % cfg.num_pins for i in range(k)]


def solve_multicolor(
    target: Target,
    cfg: GeneratorConfig,
    colors: Sequence[str] | None = None,
    progress: ProgressFn | None = None,
    progress_every: int = 100,
    channel_tone: bool = False,
) -> MulticolorResult:
    """Joint greedy for `colors` (default `cfg.thread.colors`, at least one) on `target.color`."""
    colors = tuple(c.lower() for c in (cfg.thread.colors if colors is None else colors))
    if not colors:
        raise ValueError("multicolor needs at least one thread colour (thread.colors)")
    if target.resolution != cfg.resolution:
        raise ValueError(f"target resolution {target.resolution} != cfg.resolution {cfg.resolution}")
    t0 = time.perf_counter()
    n_pins, res, k_col = cfg.num_pins, cfg.resolution, len(colors)
    alpha = cfg.thread_opacity
    bg = cfg.thread.background
    pins_xy = np.ascontiguousarray(
        pin_positions_for_image(n_pins, res, cfg.board.pin_numbering, PIN_MARGIN_PX), dtype=np.float64
    )
    tgt = np.ascontiguousarray(filter_target(target, bg).reshape(3, -1), dtype=np.float64)
    weight = channel_weights(target, cfg, channel_tone)
    strengths = np.ascontiguousarray(np.stack([filter_strength(c) for c in colors]))
    trans = np.ones((3, res * res), dtype=np.float64)
    radius = contact_radius(cfg)
    fix_arrival = radius > 0.0 and alpha * COV_MAX < 1.0

    m = max_line_pixels(res)
    buf_idx = np.empty((k_col * n_pins, m), dtype=np.int64)
    buf_cov = np.empty((k_col * n_pins, m), dtype=np.float32)
    gains_buf = np.empty(k_col * n_pins, dtype=np.float64)

    pins = np.arange(n_pins)
    used = np.zeros((k_col, n_pins, n_pins), dtype=bool)
    window = history_window(cfg)
    last_left = np.full((k_col, n_pins), -(10**9), dtype=np.int64)
    currents = np.array(start_pins(cfg, k_col), dtype=np.int64)
    prevs = np.full(k_col, -1, dtype=np.int64)
    starts = [(0.0, 0.0)] * k_col  # where each colour's last line left its start pin
    sequences: list[list[int]] = [[int(c)] for c in currents]
    steps: list[int] = []
    gains: list[float] = []
    last_good, no_gain, stop = 0, 0, "max_lines"

    for step in range(cfg.max_lines):
        threads, cands = [], []
        for k in range(k_col):
            d = np.abs(pins - currents[k])
            ring = np.minimum(d, n_pins - d)
            ok = (ring >= cfg.min_distance) & ~used[k, currents[k]] & (last_left[k] < step - window)
            c = pins[ok]
            cands.append(c)
            threads.append(np.full(c.size, k, dtype=np.int64))
        cand_pin = np.concatenate(cands)
        if cand_pin.size == 0:
            stop = "no_candidates"
            break
        cand_thread = np.concatenate(threads)
        out = gains_buf[: cand_pin.size]
        _evaluate(
            pins_xy, prevs, currents, cand_thread, cand_pin, strengths, radius, res,
            trans, tgt, weight, alpha, buf_idx, buf_cov, out,
        )  # fmt: skip
        best = int(np.argmax(out))
        k, j, g = int(cand_thread[best]), int(cand_pin[best]), float(out[best])
        if g <= 0.0:
            no_gain += 1
            if cfg.stop_when_no_gain and no_gain >= cfg.patience:
                stop = "no_gain"
                break
        else:
            no_gain = 0

        cur, prev, s = int(currents[k]), int(prevs[k]), strengths[k]
        cx, cy = pins_xy[cur]
        bi, bc = buf_idx[0], buf_cov[0]
        if fix_arrival and prev >= 0:
            ax, ay = arrival(pins_xy, prev, cur, j, radius)
            sx, sy = starts[k]
            _apply(pins_xy, prev, cur, sx, sy, cx, cy, res, trans, alpha, s, -1.0, bi, bc)
            _apply(pins_xy, prev, cur, sx, sy, ax, ay, res, trans, alpha, s, 1.0, bi, bc)
        starts[k] = departure(pins_xy, prev, cur, j, radius)
        bx, by = pins_xy[j]
        _apply(pins_xy, cur, j, *starts[k], bx, by, res, trans, alpha, s, 1.0, bi, bc)
        used[k, cur, j] = used[k, j, cur] = True
        last_left[k, cur] = step
        sequences[k].append(j)
        prevs[k], currents[k] = cur, j
        steps.append(k)
        gains.append(g)
        if g > 0.0:
            last_good = len(gains)
        if progress is not None and (step + 1) % progress_every == 0:
            progress(step + 1, cfg.max_lines)

    if stop == "no_gain" and last_good < len(gains):
        for k in steps[last_good:]:  # drop the trailing non-improving lines (latest last)
            sequences[k].pop()
        steps, gains = steps[:last_good], gains[:last_good]
    final = render_transmission(pins_xy, list(zip(sequences, strengths, strict=True)), res, alpha, radius)
    if progress is not None:
        progress(len(gains), cfg.max_lines)
    return MulticolorResult(
        colors=colors,
        sequences=tuple(sequences),
        steps=np.asarray(steps, dtype=np.int64),
        gains=np.asarray(gains, dtype=np.float64),
        transmission=final,
        elapsed_s=time.perf_counter() - t0,
        stop_reason=stop,
    )


def color_error(
    target: Target, transmission: np.ndarray, cfg: GeneratorConfig, channel_tone: bool = False
) -> float:
    """Objective of the solver: sum_ch w_ch * (T - T*)^2 (`channel_weights`)."""
    tgt = filter_target(target, cfg.thread.background).astype(np.float64).reshape(3, -1)
    r = np.asarray(transmission, dtype=np.float64).reshape(3, -1) - tgt
    return float(np.sum(channel_weights(target, cfg, channel_tone) * r * r))


def prefix_sequences(result: MulticolorResult, lines: int) -> list[list[int]]:
    """Pin paths of each colour after the first `lines` steps of the stringing order."""
    counts = np.bincount(result.steps[:lines], minlength=len(result.colors))
    return [seq[: int(n) + 1] for seq, n in zip(result.sequences, counts, strict=True)]


def render_multicolor(
    result: MulticolorResult,
    cfg: GeneratorConfig,
    size: int | None = None,
    lines: int | None = None,
) -> np.ndarray:
    """Transmission (3, S, S) of the result (or its first `lines` steps) at `size` px."""
    size = cfg.resolution if size is None else size
    scale = size / cfg.resolution
    xy = pin_positions_for_image(cfg.num_pins, size, cfg.board.pin_numbering, PIN_MARGIN_PX * scale)
    seqs = list(result.sequences) if lines is None else prefix_sequences(result, lines)
    threads = list(zip(seqs, result.colors, strict=True))
    return render_transmission(xy, threads, size, cfg.thread_opacity * scale, contact_radius(cfg, size))


def multicolor_preview(result: MulticolorResult, cfg: GeneratorConfig, size: int = 2048) -> np.ndarray:
    """uint8 RGB preview of the coloured threads on the board."""
    return compose_filter_rgb(render_multicolor(result, cfg, size), cfg.thread.background)


def stringing_order(
    colors: Sequence[str],
    lines_per_color: Sequence[int],
    parts: int = 4,
    min_part_lines: int = 60,
) -> list[tuple[int, int, int]]:
    """Parts (thread, start, end) in stringing order (docs/03 §3.5, schema v2 `order`).

    Each colour's path is split into p_k = clamp(lines_k // min_part_lines, 1, parts) contiguous
    parts of near-equal length; `start` / `end` index the colour's pin path (lines start..end-1,
    the part strings pins path[start] .. path[end]). Part j of colour k goes to round
    floor(j * P / p_k), P = max p_k, so every colour is spread over the whole work; inside a
    round the light colours come first (light -> dark, dark threads end on top as in the video).
    The final image does not depend on this order (colour-filter model)."""
    if len(colors) != len(lines_per_color):
        raise ValueError("colors and lines_per_color differ in length")
    split = []
    for n in lines_per_color:
        n = int(n)
        if n < 0:
            raise ValueError("negative line count")
        split.append(0 if n == 0 else int(np.clip(n // min_part_lines, 1, parts)))
    rounds = max(split, default=0)
    lum = [relative_luminance(c) for c in colors]
    items = []
    for k, (n, p) in enumerate(zip(lines_per_color, split, strict=True)):
        if p == 0:
            continue
        bounds = [round(j * int(n) / p) for j in range(p + 1)]
        for j in range(p):
            items.append((j * rounds // p, -lum[k], k, bounds[j], bounds[j + 1]))
    items.sort()
    return [(k, a, b) for _, _, k, a, b in items]


__all__ = [
    "MulticolorResult",
    "color_error",
    "color_gain",
    "multicolor_preview",
    "prefix_sequences",
    "render_multicolor",
    "solve_multicolor",
    "start_pins",
    "stringing_order",
]
