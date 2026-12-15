"""Draw Speed: time -> cumulative line count L(t), holds, markers.json. Spec: docs/04 §7. Roadmap task 2.4.

The schedule is built per line: line k takes d[k] seconds (equivalent to integrating a speed v(t),
but exact for counting). Frame f is shown at t_f = f / fps and displays every line that has ended
by t_f; `progress[f]` is the fraction of the line being pulled (used for the hand later).

Modes (docs/04 §7.1):
- target_duration: `target_duration_s` is the TOTAL video length (intro + drawing + holds + outro);
  the cruise speed is solved so the drawing fills the remaining time exactly.
- lines_per_second: cruise speed = `lines_per_second` (the profile still applies around it).
- realtime: every line takes `realtime_seconds_per_line` (profile ignored).

Profiles: segments (consecutive shares of the lines at fixed seconds per line; absolute in the
lines_per_second / realtime modes, scaled to fit in target_duration); constant; ramp (slow first
lines, then speed growing exponentially IN TIME for `accel_portion` of the drawing time, cruise,
symmetric deceleration over the last `end_slow_lines`); custom (relative speed curve over progress,
linearly interpolated).
Fatigue (`timing.fatigue`, docs/04 §7.1): the per-line durations are multiplied by a human pace
factor (slow drift + per-line jitter + gradual tiring + occasional rests) and renormalised, so the
total is unchanged. `line_pace` (mean ~1, rests included) also sets the hand's real-time line length
in timelapse mode; `line_rest` is the share of each line spent resting before the gesture.
Note: `accel_portion` is a fraction of the drawing TIME, not of the lines: an exponential ramp from
~1 to ~200 lines/s spread over 15% of the lines would alone take ~16 s for 4000 lines.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from stringart.config import FatigueConfig, TimingConfig

PHASE_INTRO, PHASE_DRAW, PHASE_HOLD, PHASE_OUTRO = 0, 1, 2, 3
CHANGE_MAX_SHARE = 0.4
"""target_duration: thread changes take at most this share of the time left after intro, outro and
holds; longer changes are shortened (with a warning)."""
PHASE_NAMES = ("intro", "draw", "hold", "outro")
_EPS = 1e-9


@dataclass(frozen=True)
class Hold:
    """A pause after `after_lines` lines, from `start_s` for `seconds`; kind "change" is a thread
    change between colour parts (multicolor, task 5.16)."""

    after_lines: int
    start_s: float
    seconds: float
    kind: str = "hold"


@dataclass(frozen=True)
class Timeline:
    """Per-line schedule and per-frame state of a making-of video."""

    fps: float
    num_lines: int
    intro_s: float
    outro_s: float
    line_durations: np.ndarray  # (K,) seconds
    line_start: np.ndarray  # (K,) absolute seconds
    line_end: np.ndarray  # (K,) absolute seconds
    holds: tuple[Hold, ...]
    draw_end_s: float
    cruise_lines_per_second: float
    n_frames: int
    committed: np.ndarray = field(repr=False)  # (n_frames,) int64 lines fully strung at each frame
    progress: np.ndarray = field(repr=False)  # (n_frames,) float64 fraction of the line in progress
    phase: np.ndarray = field(repr=False)  # (n_frames,) uint8, see PHASE_NAMES
    line_pace: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)  # (K,) human pace
    line_rest: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)  # (K,) rest share

    @property
    def duration_s(self) -> float:
        """Video length = n_frames / fps."""
        return self.n_frames / self.fps

    def frame_time(self, f: int) -> float:
        """Display time of frame f."""
        return f / self.fps

    def time_at_progress(self, fraction: float) -> float:
        """Time when ceil(fraction * K) lines are strung (0 lines -> end of intro)."""
        n = int(math.ceil(min(max(fraction, 0.0), 1.0) * self.num_lines - _EPS))
        return self.intro_s if n <= 0 else float(self.line_end[n - 1])

    def markers(self) -> dict:
        """Timing marks for editors (docs/04 §7.2): progress 25/50/75/100 %, phases, holds."""
        marks = {}
        for pct in (25, 50, 75, 100):
            t = self.time_at_progress(pct / 100)
            marks[f"{pct}%"] = {"time_s": round(t, 3), "frame": int(math.ceil(t * self.fps - _EPS))}
        return {
            "fps": self.fps,
            "n_frames": self.n_frames,
            "duration_s": round(self.duration_s, 3),
            "num_lines": self.num_lines,
            "intro_end_s": round(self.intro_s, 3),
            "draw_end_s": round(self.draw_end_s, 3),
            "outro_start_s": round(self.draw_end_s, 3),
            "cruise_lines_per_second": round(self.cruise_lines_per_second, 3),
            "progress": marks,
            "holds": [
                {"after_lines": h.after_lines, "start_s": round(h.start_s, 3), "seconds": h.seconds}
                for h in self.holds
                if h.kind == "hold"
            ],
            "color_changes": [
                {"after_lines": h.after_lines, "start_s": round(h.start_s, 3), "seconds": h.seconds}
                for h in self.holds
                if h.kind == "change"
            ],
        }


def write_markers(timeline: Timeline, path: Path) -> Path:
    """Write markers.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(timeline.markers(), indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------- per-line durations


def _ramp_durations(k: int, cfg: TimingConfig, v: float, t_acc: float) -> np.ndarray:
    """slow lines -> exponential (in time) acceleration lasting t_acc -> cruise (optionally easing down to
    cruise_slowdown x the speed) -> symmetric slow end."""
    d_cruise = 1.0 / v
    r = cfg.ramp
    d_slow = max(r.slow_seconds_per_line, d_cruise)  # the "slow" part is never faster than cruise
    n_slow = min(r.slow_lines, k)
    n_end = min(r.end_slow_lines, k - n_slow)
    free = k - n_slow - n_end

    acc = np.empty(0)
    v0 = 1.0 / d_slow
    if free > 0 and t_acc > 0 and v > v0 * (1 + 1e-9):
        # v(t) = v0 * exp(lam * t), lam = ln(v / v0) / t_acc; L(t) = v0 / lam * (exp(lam * t) - 1)
        lam = math.log(v / v0) / t_acc
        n_acc = min(int((v - v0) / lam), free)
        if n_acc > 0:
            ends = np.log1p(lam * np.arange(1, n_acc + 1) / v0) / lam
            acc = np.diff(np.concatenate([[0.0], ends]))
    n_cruise = free - len(acc)
    # cruise: speed eases from v down to cruise_slowdown * v (exponential in the line index), so the
    # structure-giving early lines go by faster than the late darkening lines (earlier "hook")
    cruise = d_cruise / r.cruise_slowdown ** (np.arange(n_cruise) / max(n_cruise - 1, 1))
    d_last = float(cruise[-1]) if n_cruise else d_cruise
    ratio = min(d_last / d_slow, 1.0)
    tail = d_last * (1.0 / ratio) ** (np.arange(1, n_end + 1) / n_end) if n_end else np.empty(0)
    return np.concatenate([np.full(n_slow, d_slow), acc, cruise, tail])


def _relative_speed(k: int, cfg: TimingConfig) -> np.ndarray:
    xs, ys = zip(*cfg.custom_curve, strict=True)
    return np.interp((np.arange(k) + 0.5) / k, xs, ys)


def segment_durations(k: int, cfg: TimingConfig) -> np.ndarray:
    """speed_profile 'segments': seconds per line, segment by segment. Boundaries are rounded to whole
    lines; the last segment (or one without `portion`) runs to the last line."""
    d = np.empty(max(k, 0))
    start, acc = 0, 0.0
    for i, seg in enumerate(cfg.segments):
        last = i == len(cfg.segments) - 1
        acc += seg.portion or 0.0
        end = k if (last or seg.portion is None) else min(int(round(acc * k)), k)
        d[start:end] = seg.seconds_per_line
        start = max(start, end)
    return d


def line_durations(k: int, cfg: TimingConfig, v: float, t_draw: float | None = None) -> np.ndarray:
    """Seconds per line for cruise speed v (lines/s) under cfg.speed_profile (mode realtime ignores v).

    Ramp acceleration lasts `accel_portion * t_draw` seconds (t_draw defaults to the cruise time k / v).
    """
    if k <= 0:
        return np.empty(0)
    if cfg.speed_profile == "segments":  # absolute speeds (target_duration scales them, see build)
        return segment_durations(k, cfg)
    if cfg.mode == "realtime":
        return np.full(k, cfg.realtime_seconds_per_line)
    if cfg.speed_profile == "constant":
        return np.full(k, 1.0 / v)
    if cfg.speed_profile == "custom":
        rel = _relative_speed(k, cfg)
        return 1.0 / (v * rel / rel.max())
    t_acc = cfg.ramp.accel_portion * (k / v if t_draw is None else t_draw)
    return _ramp_durations(k, cfg, v, t_acc)


def fatigue_factors(k: int, cfg: FatigueConfig) -> tuple[np.ndarray, np.ndarray]:
    """(pace, rest share) per line: pace is the duration factor (geometric drift of mean 1 times the
    rest multiplier), rest share the part of the line spent resting (0 for normal lines)."""
    pace, rest = np.ones(max(k, 0)), np.zeros(max(k, 0))
    if k <= 0 or not cfg.active:
        return pace, rest
    rng = np.random.default_rng(cfg.seed)
    log = np.zeros(k)
    if cfg.amount > 0:  # AR(1) drift over the lines, unit variance
        rho = math.exp(-1.0 / cfg.period_lines)
        eps = rng.standard_normal(k) * math.sqrt(1.0 - rho * rho)
        x = np.empty(k)
        x[0] = rng.standard_normal()
        for i in range(1, k):
            x[i] = rho * x[i - 1] + eps[i]
        log += cfg.amount * x
    if cfg.jitter > 0:
        log += cfg.jitter * rng.standard_normal(k)
    if cfg.tiring > 0:
        log += math.log1p(cfg.tiring) * np.linspace(0.0, 1.0, k)
    pace = np.exp(log)
    pace /= pace.mean()
    if cfg.rest_every_lines > 0 and cfg.rest_lines > 0:
        is_rest = rng.random(k) < 1.0 / cfg.rest_every_lines
        is_rest[0] = False  # never right after the knot
        mult = np.where(is_rest, 1.0 + cfg.rest_lines / pace, 1.0)  # rest = rest_lines average lines
        rest = 1.0 - 1.0 / mult
        pace = pace * mult
    return pace, rest


def _solve_cruise(k: int, cfg: TimingConfig, t_draw: float) -> tuple[float, np.ndarray]:
    """Cruise speed whose schedule lasts exactly t_draw (bisection on log v)."""
    lo, hi = math.log(1e-6), math.log(1e7)
    fastest = line_durations(k, cfg, math.exp(hi), t_draw)
    if fastest.sum() > t_draw:
        warnings.warn(
            f"drawing time {t_draw:.2f}s is shorter than the slow ramp ({fastest.sum():.2f}s); "
            "scaling it down",
            stacklevel=3,
        )
        return math.exp(hi), fastest * (t_draw / fastest.sum())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if line_durations(k, cfg, math.exp(mid), t_draw).sum() > t_draw:
            lo = mid
        else:
            hi = mid
    v = math.exp(hi)
    d = line_durations(k, cfg, v, t_draw)
    return v, d * (t_draw / d.sum())  # remove the residual so the sum is exact


# ---------------------------------------------------------------- build


def change_seconds(cfg: TimingConfig, n_changes: int) -> float:
    """Length of one thread change: `color_change_s`, shortened in target_duration mode so that all
    changes take at most CHANGE_MAX_SHARE of the time left for drawing."""
    if n_changes <= 0 or cfg.color_change_s <= 0:
        return 0.0
    if cfg.mode != "target_duration":
        return cfg.color_change_s
    free = cfg.target_duration_s - cfg.intro_s - cfg.outro_s - sum(h.seconds for h in cfg.holds)
    cap = max(CHANGE_MAX_SHARE * free, 0.0) / n_changes
    if cfg.color_change_s > cap:
        warnings.warn(
            f"{n_changes} thread changes x {cfg.color_change_s:.1f}s do not fit in target_duration_s="
            f"{cfg.target_duration_s:g}: each change shortened to {cap:.2f}s (raise target_duration_s, "
            "or generate with fewer multicolor.parts)",
            stacklevel=3,
        )
        return cap
    return cfg.color_change_s


def _hold_list(k: int, cfg: TimingConfig, changes: Sequence[int] = ()) -> list[tuple[int, float, str]]:
    """(after_lines, seconds, kind) sorted; at the same line a user hold comes before a change."""
    merged: dict[int, float] = {}
    for h in cfg.holds:
        after = min(max(int(math.floor(h.at_progress * k + _EPS)), 0), k)
        merged[after] = merged.get(after, 0.0) + h.seconds
    out = [(a, s, "hold") for a, s in merged.items()]
    uniq = sorted(set(int(c) for c in changes))
    secs = change_seconds(cfg, len(uniq))
    if secs > 0:
        for a in uniq:
            if not 0 < a < k:
                raise ValueError(f"colour change after line {a} is outside (0, {k})")
            out.append((a, secs, "change"))
    return sorted(out, key=lambda h: (h[0], h[2] == "change"))


def build_timeline(num_lines: int, cfg: TimingConfig, fps: float, changes: Sequence[int] = ()) -> Timeline:
    """Schedule `num_lines` lines at `fps` according to `cfg` (docs/04 §7).

    `changes`: line counts after which the thread colour changes (multicolor parts, task 5.16); each
    inserts a `timing.color_change_s` pause (a Hold of kind "change"), counted like the holds."""
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    k = max(int(num_lines), 0)
    holds_in = _hold_list(k, cfg, changes)
    hold_total = sum(s for _, s, _ in holds_in)

    if cfg.mode == "target_duration":
        n_frames = max(int(round(cfg.target_duration_s * fps)), 1)
        draw_end = (n_frames - 1) / fps - cfg.outro_s  # the last frame shows the finished art
        t_draw = draw_end - cfg.intro_s - hold_total
        if k > 0 and t_draw <= 0:
            raise ValueError(
                f"target_duration_s={cfg.target_duration_s} leaves no time to draw "
                f"(intro {cfg.intro_s}s + outro {cfg.outro_s}s + holds {hold_total}s)"
            )
        if k > 0 and cfg.speed_profile == "segments":  # relative speeds fitted into the duration
            d = segment_durations(k, cfg)
            d = d * (t_draw / d.sum())
            v = k / t_draw
        else:
            v, d = _solve_cruise(k, cfg, t_draw) if k > 0 else (0.0, np.empty(0))
    else:
        v = cfg.lines_per_second if cfg.mode == "lines_per_second" else 1.0 / cfg.realtime_seconds_per_line
        d = line_durations(k, cfg, v)
        draw_end = cfg.intro_s + float(d.sum()) + hold_total
        n_frames = max(int(round((draw_end + cfg.outro_s) * fps)), 1)
        n_frames = max(n_frames, int(math.ceil(draw_end * fps - _EPS)) + 1)  # last frame shows all lines

    pace, rest = fatigue_factors(k, cfg.fatigue)
    if k > 0 and cfg.fatigue.active:  # human pace: same total, uneven lines
        d2 = d * pace
        d = d2 * (float(d.sum()) / float(d2.sum()))

    # absolute start/end per line, inserting holds before line `after`
    offsets = np.zeros(k + 1)
    holds: list[Hold] = []
    cum = np.concatenate([[0.0], np.cumsum(d)])
    run = 0.0
    for after, secs, kind in holds_in:  # sorted: each pause starts where the previous ones ended
        holds.append(Hold(after, float(cfg.intro_s + cum[after] + run), secs, kind))
        run += secs
        offsets[after:] += secs
    start = cfg.intro_s + cum[:-1] + offsets[:-1]
    end = start + d
    if k > 0:
        end[-1] = draw_end - (offsets[k] - offsets[k - 1])  # exact; a final hold may follow
    draw_end = float(cfg.intro_s if k == 0 else end[-1] + (offsets[k] - offsets[k - 1]))

    t = np.arange(n_frames) / fps
    committed = np.searchsorted(end, t + _EPS, side="right").astype(np.int64)
    progress = np.zeros(n_frames)
    pulling = committed < k
    c = committed[pulling]
    if c.size:
        progress[pulling] = np.clip((t[pulling] - start[c]) / d[c], 0.0, 1.0)
    phase = np.full(n_frames, PHASE_DRAW, dtype=np.uint8)
    for h in holds:
        phase[(t >= h.start_s - _EPS) & (t < h.start_s + h.seconds - _EPS)] = PHASE_HOLD
    phase[t < cfg.intro_s - _EPS] = PHASE_INTRO
    phase[t >= draw_end - _EPS] = PHASE_OUTRO
    if k > 0:
        progress[phase != PHASE_DRAW] = 0.0

    return Timeline(
        fps=float(fps),
        num_lines=k,
        intro_s=cfg.intro_s,
        outro_s=cfg.outro_s,
        line_durations=d,
        line_start=start,
        line_end=end,
        holds=tuple(holds),
        draw_end_s=draw_end,
        cruise_lines_per_second=float(v),
        n_frames=n_frames,
        committed=committed,
        progress=progress,
        phase=phase,
        line_pace=pace,
        line_rest=rest,
    )
