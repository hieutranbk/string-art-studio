"""Generator v2 pipeline (task 5.5). Spec: docs/09 §A.2.5, docs/03 §5.

`algorithm: linear`: line matrix -> relaxed FISTA solve -> binarize -> refine -> one thread (euler).
`refine.after_greedy`: greedy v1 -> refine its lines -> one thread.

Both keep the final thread within `max_lines`: refine works with a budget of max_lines minus the
expected bridge count (~num_pins / 4: about half the pins end up with odd degree), and when the
bridges still overshoot, the least harmful lines are trimmed and the set re-threaded.
The result quacks like `GreedyResult` (sequence, brightness, elapsed_s, stop_reason, num_lines),
plus `extra_stats` written into `stats` of *.stringart.json (schema unchanged).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from stringart.config import GeneratorConfig
from stringart.generator.darkness import render_brightness
from stringart.generator.euler import EulerResult, euler_path
from stringart.generator.greedy import GreedyResult, contact_radius
from stringart.generator.linear import LineMatrix, log_target, matrix_for_config, solve_relaxed
from stringart.generator.preprocess import PIN_MARGIN_PX, Target
from stringart.generator.refine import binarize, line_error, refine, trim
from stringart.geometry.pins import pin_positions_for_image

ProgressFn = Callable[[int, int], None]
MAX_RETHREAD = 8
# v2 stages report progress(done, V2_PROGRESS_TOTAL): phase progress, told apart from greedy lines
V2_PROGRESS_TOTAL = 1_000_000


@dataclass(frozen=True)
class V2Result:
    """Solver output of the v2 pipelines; same fields as `GreedyResult` where the exporter needs them."""

    sequence: list[int]  # 0-based, includes the start pin
    brightness: np.ndarray  # (R, R) float64
    elapsed_s: float
    stop_reason: str  # refine stop reason: converged / max_rounds / time_budget
    extra_stats: dict = field(default_factory=dict)

    @property
    def num_lines(self) -> int:
        """Number of strung chords."""
        return len(self.sequence) - 1


def _sig(v: float) -> float:
    """6 significant digits for stats (errors scale with the image size)."""
    return float(f"{v:.6g}")


def bridge_reserve(cfg: GeneratorConfig) -> int:
    """Lines kept free for euler bridges (measured: odd pins ~ num_pins / 2, bridges ~ odd / 2)."""
    return cfg.num_pins // 4


def _scaled(progress: ProgressFn | None) -> Callable[[float], None]:
    def report(frac: float) -> None:
        if progress is not None:
            t = V2_PROGRESS_TOTAL
            progress(int(round(min(max(frac, 0.0), 1.0) * t)), t)

    return report


def _thread(
    lm: LineMatrix, x: np.ndarray, d: np.ndarray, w: np.ndarray, cfg: GeneratorConfig
) -> tuple[EulerResult, int]:
    """euler_path within max_lines: trim and re-thread while the bridges overshoot."""
    trimmed = 0
    for _ in range(MAX_RETHREAD):
        e = euler_path(lm, x, d, w, start_pin=cfg.start_pin)
        over = e.num_lines - cfg.max_lines
        if over <= 0:
            break
        keep = max(int(x.sum()) - over, 1)
        trimmed += int(x.sum()) - keep
        x = trim(lm, x, d, w, keep)
    return e, trimmed


def _refine_kwargs(cfg: GeneratorConfig) -> dict:
    r = cfg.refine
    return {
        "max_rounds": r.max_rounds,
        "time_budget_s": r.time_budget_s,
        "swap_candidates": r.swap_candidates,
        "swap_pool": r.swap_pool,
    }


def final_brightness(cfg: GeneratorConfig, sequence: list[int]) -> np.ndarray:
    """Canvas of the threaded path with the shared contact geometry (docs/03 §3.1); the line matrix
    of refine / euler models lines between pin centres."""
    res = cfg.resolution
    xy = pin_positions_for_image(cfg.num_pins, res, cfg.board.pin_numbering, PIN_MARGIN_PX)
    return render_brightness(xy, sequence, res, cfg.thread_opacity, contact_radius(cfg))


def _canvas_error(brightness: np.ndarray, d: np.ndarray, w: np.ndarray) -> float:
    r = d - (1.0 - brightness.ravel())
    return float(np.sum(w * r * r))


def _finish(
    cfg: GeneratorConfig,
    e: EulerResult,
    t0: float,
    stop: str,
    stats: dict,
    d: np.ndarray,
    w: np.ndarray,
) -> V2Result:
    sequence = [int(p) for p in e.sequence]
    brightness = final_brightness(cfg, sequence)
    stats["bridges"] = len(e.bridges)
    stats["odd_pins"] = e.odd_before
    stats["error_final"] = _sig(_canvas_error(brightness, d, w))  # with the contact geometry
    return V2Result(
        sequence=sequence,
        brightness=brightness,
        elapsed_s=time.perf_counter() - t0,
        stop_reason=stop,
        extra_stats=stats,
    )


def _arrays(target: Target) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.ascontiguousarray(target.darkness, dtype=np.float64).ravel(),
        np.ascontiguousarray(target.importance, dtype=np.float64).ravel(),
    )


def solve_linear(target: Target, cfg: GeneratorConfig, progress: ProgressFn | None = None) -> V2Result:
    """Generator v2 (`algorithm: linear`). `progress(done, V2_PROGRESS_TOTAL)` by phase: relaxed
    solve 0-50%, refine 50-95%, threading 95-100%."""
    t0 = time.perf_counter()
    report = _scaled(progress)
    d, w = _arrays(target)
    lm = matrix_for_config(cfg, target)
    t_build = time.perf_counter()

    lin = cfg.linear
    rel = solve_relaxed(
        lm,
        log_target(target.darkness, lin.log_eps),
        w,
        lin.max_iter,
        lin.tol,
        seed=cfg.seed,
        callback=lambda k, f: report(0.5 * k / lin.max_iter),
    )
    t_relax = time.perf_counter()

    budget = max(cfg.max_lines - bridge_reserve(cfg), 1)
    xb = binarize(lm, rel.x, d, w, budget)
    err_bin = line_error(lm, xb, d, w)
    t_bin = time.perf_counter()
    rounds = max(cfg.refine.max_rounds, 1)
    r = refine(
        lm, xb, d, w, budget, callback=lambda k, e: report(0.5 + 0.45 * k / rounds), **_refine_kwargs(cfg)
    )
    t_ref = time.perf_counter()
    e, trimmed = _thread(lm, r.x, d, w, cfg)
    report(1.0)
    t_end = time.perf_counter()

    stats = {
        "candidates": lm.num_lines,
        "relaxed_iterations": rel.iterations,
        "refine_rounds": r.rounds,
        "trimmed": trimmed,
        "error_binarized": _sig(err_bin),
        "error_refined": _sig(r.errors[-1]),
        "phase_s": {
            "matrix": round(t_build - t0, 3),
            "relaxed": round(t_relax - t_build, 3),
            "binarize": round(t_bin - t_relax, 3),
            "refine": round(t_ref - t_bin, 3),
            "euler": round(t_end - t_ref, 3),
        },
    }
    return _finish(cfg, e, t0, r.stop_reason, stats, d, w)


def refine_greedy(
    target: Target, cfg: GeneratorConfig, greedy: GreedyResult, progress: ProgressFn | None = None
) -> V2Result:
    """`refine.after_greedy`: refine the greedy lines on the exact model, then re-thread them
    (line count kept within the greedy's own count and max_lines)."""
    t0 = time.perf_counter()
    report = _scaled(progress)
    d, w = _arrays(target)
    lm = matrix_for_config(cfg, target)
    x0 = lm.counts_from_sequence(np.asarray(greedy.sequence))
    err_greedy = _canvas_error(greedy.brightness, d, w)  # same geometry as error_final
    budget = max(min(int(x0.sum()), cfg.max_lines) - bridge_reserve(cfg), 1)
    x0 = trim(lm, x0, d, w, budget)
    t_trim = time.perf_counter()
    rounds = max(cfg.refine.max_rounds, 1)
    r = refine(
        lm,
        x0,
        d,
        w,
        budget,
        upper=max(1, int(x0.max(initial=0))),
        callback=lambda k, e: report(0.95 * k / rounds),
        **_refine_kwargs(cfg),
    )
    t_ref = time.perf_counter()
    e, trimmed = _thread(lm, r.x, d, w, cfg)
    report(1.0)
    t_end = time.perf_counter()
    stats = {
        "greedy_lines": greedy.num_lines,
        "greedy_stop_reason": greedy.stop_reason,
        "refine_rounds": r.rounds,
        "trimmed": trimmed,
        "error_greedy": _sig(err_greedy),
        "error_refined": _sig(r.errors[-1]),
        "phase_s": {
            "greedy": round(greedy.elapsed_s, 3),
            "matrix_trim": round(t_trim - t0, 3),
            "refine": round(t_ref - t_trim, 3),
            "euler": round(t_end - t_ref, 3),
        },
    }
    res = _finish(cfg, e, t0, r.stop_reason, stats, d, w)
    return V2Result(
        sequence=res.sequence,
        brightness=res.brightness,
        elapsed_s=res.elapsed_s + greedy.elapsed_s,
        stop_reason=res.stop_reason,
        extra_stats=res.extra_stats,
    )


__all__ = ["V2_PROGRESS_TOTAL", "V2Result", "bridge_reserve", "refine_greedy", "solve_linear"]
