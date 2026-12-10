from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, load_scene_config
from stringart.render.hand import (
    BLUR_STEP_PX,
    FAST_LINE_S,
    FULL_GESTURE_S,
    SHUTTER,
    HandAnimator,
    HandMotion,
    LineGesture,
    load_hand_set,
)
from stringart.render.scene import scene_geometry

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
FPS = 30.0


def ramp_schedule() -> np.ndarray:
    """Line durations: 10 slow lines, exponential speed-up to 200 lines/s, 3 s at 200/s, slow-down."""
    d = [1.0] * 10
    t = 0.0
    while t < 2.0:  # accelerate 1 -> 200 lines/s in 2 s (exponential in time)
        lps = 200.0 ** (t / 2.0)
        d.append(1.0 / lps)
        t += d[-1]
    d += [1 / 200] * 600
    t = 0.0
    while t < 1.5:  # decelerate 200 -> 2 lines/s
        lps = 200.0 * (2 / 200.0) ** (t / 1.5)
        d.append(1.0 / lps)
        t += d[-1]
    d += [1.0] * 3
    return np.array(d)


def _sequence(n_lines: int, n_pins: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [0]
    while len(seq) < n_lines + 1:
        p = int(rng.integers(n_pins))
        if min(abs(p - seq[-1]), n_pins - abs(p - seq[-1])) > 15:
            seq.append(p)
    return np.array(seq)


def setup(fast_mode: str = "sweep"):
    scene = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    cfg = scene.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands", "fast_mode": fast_mode})
    geo = scene_geometry(scene, 200, PinNumbering())
    d = ramp_schedule()
    start = 0.5 + np.concatenate([[0.0], np.cumsum(d)[:-1]])
    end = start + d
    seq = _sequence(len(d))
    anim = HandAnimator(cfg, geo, (1080, 1920), seq, start, end, sprites=load_hand_set(SET_DIR))
    return anim, geo, start, end, FPS


@pytest.fixture(scope="module")
def run():
    anim, geo, start, end, fps = setup()
    xy, w, n = [], [], []
    for f in range(int((end[-1] + 0.5) * fps)):
        s = anim.samples(f / fps, 1 / fps)
        xy.append(s[-1][0].xy)
        w.append(anim.fast_weight)
        n.append(len(s))
    return anim, geo, np.array(xy), np.array(w), np.array(n)


def test_gesture_shortens_on_faster_lines() -> None:
    a, b, c, ctr = np.array([0.0, 400.0]), np.array([0.0, -400.0]), np.array([300.0, 300.0]), np.zeros(2)
    full = LineGesture(np.array([10.0, 400.0]), a, b, c, ctr, 0.0, 1.0, 11.0, 1.0, (0.15, 0.6, 0.25), 0.05)
    short = LineGesture(
        np.array([10.0, 400.0]), a, b, c, ctr, 0.0, 0.08, 11.0, 1.0, (0.0, 0.7, 0.3), 0.05, intensity=0.0
    )
    assert abs(full.sweep) > np.pi / 2
    assert abs(short.sweep) == pytest.approx(min(abs(full.sweep), np.pi / 2))
    assert np.allclose(short.end_xy, full.end_xy)  # both leave towards the next pin
    assert short.t_tug == short.t0  # no tug


def test_pose_policy_by_line_duration() -> None:
    scene = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    geo = scene_geometry(scene, 200, PinNumbering())
    seq = _sequence(6)
    for d, expected in ((1.0, {"tug", "wrap_a", "wrap_b"}), (0.2, {"wrap_a"}), (0.1, {"pinch"})):
        start = np.arange(6) * d
        m = HandMotion(scene.hands, geo, seq, start, start + d, noise=False)
        poses = {m.state(t).pose for t in np.linspace(start[1], start[4] - 1e-6, 300)}
        assert expected <= poses, d
        if d < FULL_GESTURE_S:
            assert "tug" not in poses and "wrap_b" not in poses
        if d == 0.1:
            assert poses == {"pinch"}
        g = m.gesture(2)
        tug_share = (g.t_tug - g.t0) / d
        if d >= FULL_GESTURE_S:
            assert tug_share > 0.1
        elif d <= FAST_LINE_S:
            assert tug_share == 0.0
        else:
            assert 0.0 < tug_share < 0.1


def test_glides_along_the_rim_at_200_lines_per_second(run) -> None:
    anim, geo, xy, w, _ = run
    fast = w > 0.99
    assert fast.sum() > 60  # well over two seconds of gliding
    r = np.hypot(*(xy[fast] - geo.center).T)
    assert np.all(np.abs(r - anim.rim_radius) < 0.06 * anim.rim_radius)  # on the rim, off the portrait
    step = np.hypot(*np.diff(xy, axis=0).T)
    board = 2 * geo.outer_radius
    assert step[fast[1:]].max() < 0.06 * board  # smooth glide: < ~55 px per frame at 1080p


def test_no_jump_when_the_timeline_accelerates(run) -> None:
    _, geo, xy, w, _ = run
    acc = np.hypot(*np.diff(xy, 2, axis=0).T)  # px / frame^2
    slow = w[2:] < 1e-3
    trans = (w[2:] >= 1e-3) & (w[2:] <= 0.99)
    assert trans.sum() > 5
    # changing regime is never more abrupt than the planned slow gestures themselves
    assert acc[trans].max() <= 1.1 * acc[slow].max()
    assert acc.max() <= 1.1 * acc[slow].max()


def test_motion_blur_samples_follow_the_speed(run) -> None:
    anim, _, xy, _, n = run
    assert n.max() <= anim.cfg.motion_blur_samples and n.max() > 1
    travel = np.hypot(*np.diff(xy, axis=0).T)  # travel of frame i -> sample count of frame i + 1
    nxt = n[2:]
    prev = travel[:-1]
    assert (nxt[prev < BLUR_STEP_PX] == 1).all()  # still hand: no blur
    assert (nxt[prev * SHUTTER > 4 * BLUR_STEP_PX] >= 4).all()  # fast hand: several sub-frames


def test_fade_mode_hides_the_hand_when_very_fast() -> None:
    anim, _, start, end, fps = setup(fast_mode="fade")
    ops = []
    for f in range(int((end[-1] + 0.5) * fps)):
        anim.place(f / fps)
        ops.append(anim.opacity)
    ops = np.array(ops)
    assert ops.min() < 0.05 and ops[: int(5 * fps)].min() == pytest.approx(1.0) and ops[-1] > 0.9
    assert np.abs(np.diff(ops)).max() < 0.15  # fades, never pops
