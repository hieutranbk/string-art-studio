from pathlib import Path

import numpy as np
import pytest

from stringart.config import FatigueConfig, PinNumbering, SceneConfig, TimingConfig, load_scene_config
from stringart.render.hand import HandAnimator, TimelapseClock, load_hand_set
from stringart.render.scene import scene_geometry
from stringart.render.timeline import build_timeline, fatigue_factors

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
W, H, FPS = 1080, 1920, 30.0
FATIGUE = FatigueConfig(amount=0.25, jitter=0.15, tiring=0.15, rest_every_lines=40, rest_lines=4, seed=3)


@pytest.fixture(scope="module")
def scene() -> SceneConfig:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    hands = cfg.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands"})
    return cfg.model_copy(update={"hands": hands})


def _sequence(n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [0]
    while len(seq) < n:
        nxt = int((seq[-1] + rng.integers(20, 180)) % 200)
        seq.append(nxt)
    return np.array(seq)


def _run(scene: SceneConfig, seq: np.ndarray, seconds_per_line: float, fast_mode: str, fatigue=None):
    timing = TimingConfig(
        mode="realtime", realtime_seconds_per_line=seconds_per_line, speed_profile="constant",
        fatigue=fatigue or FatigueConfig(),
    )  # fmt: skip
    tl = build_timeline(len(seq) - 1, timing, FPS)
    geo = scene_geometry(scene, 200, PinNumbering())
    cfg = scene.hands.model_copy(update={"fast_mode": fast_mode})
    anim = HandAnimator(
        cfg, geo, (W, H), seq, tl.line_start, tl.line_end, sprites=load_hand_set(SET_DIR),
        intro_start=0.0, outro_end=tl.duration_s, line_pace=tl.line_pace, line_rest=tl.line_rest,
    )  # fmt: skip
    states = []
    for f in range(tl.n_frames):
        t = f / FPS
        st, pl = anim.samples(t, 1 / FPS)[-1]
        states.append((t, st, pl))
    return anim, tl, geo, states


def test_clock_is_monotonic_continuous_and_exact_at_commits() -> None:
    start = np.array([2.0, 2.2, 2.5, 3.5])  # hold of 0.8 s before line 3
    end = np.array([2.2, 2.5, 2.7, 3.6])
    clock = TimelapseClock(start, end, np.array([5.0, 4.0, 6.0, 5.0]))
    assert clock(1.0) == 1.0 and clock(2.0) == 2.0  # the intro runs at real speed
    assert list(clock.real_end) == pytest.approx([7.0, 11.0, 17.0, 22.8])
    assert [clock(e) for e in end] == pytest.approx(list(clock.real_end))
    assert clock(3.0) == pytest.approx(17.3)  # the hold runs 1:1
    assert clock(4.6) == pytest.approx(23.8)  # so does the outro
    ts = np.linspace(0, 5, 2001)
    real = np.array([clock(t) for t in ts])
    assert np.all(np.diff(real) > 0)
    # a line slower in the video than in real life is shown at real speed (never slow motion)
    slow = TimelapseClock(np.array([0.0]), np.array([10.0]), np.array([4.0]))
    assert slow(5.0) == pytest.approx(5.0)


def test_fatigue_keeps_the_total_and_varies_the_pace() -> None:
    base = TimingConfig(mode="realtime", realtime_seconds_per_line=0.2, speed_profile="constant")
    tired = base.model_copy(update={"fatigue": FATIGUE})
    a, b = build_timeline(2000, base, FPS), build_timeline(2000, tired, FPS)
    assert a.duration_s == b.duration_s and b.line_end[-1] == pytest.approx(a.line_end[-1])
    d = b.line_durations
    normal = b.line_rest == 0
    assert np.std(np.log(d[normal])) > 0.2  # uneven lines
    tiring = build_timeline(2000, base.model_copy(update={"fatigue": FatigueConfig(tiring=0.3)}), FPS)
    assert tiring.line_durations[-1] / tiring.line_durations[0] == pytest.approx(1.3)  # tired at the end
    rests = np.flatnonzero(~normal)
    assert 20 < len(rests) < 90 and 0 not in rests
    assert np.median(d[rests]) > 3 * np.median(d[normal])  # a rest lasts ~4 lines
    assert np.all(d > 0) and np.all(np.isfinite(d))
    # deterministic, and off by default
    p1, r1 = fatigue_factors(500, FATIGUE)
    p2, r2 = fatigue_factors(500, FATIGUE)
    assert np.array_equal(p1, p2) and np.array_equal(r1, r2)
    p0, r0 = fatigue_factors(500, FatigueConfig())
    assert np.all(p0 == 1) and np.all(r0 == 0)
    assert np.array_equal(a.line_durations, np.full(2000, 0.2))


def test_timelapse_hand_visits_the_whole_board(scene: SceneConfig) -> None:
    """Fast lines: the timelapse hand is sampled anywhere on its real path (inside the board too),
    the rim glide (sweep) keeps it on the rim."""
    seq = _sequence(121)
    fractions = {}
    for mode in ("timelapse", "sweep"):
        anim, tl, geo, states = _run(scene, seq, 0.11, mode)  # not a whole number of frames
        c, r = np.asarray(geo.center), geo.pin_circle_radius
        drawing = [st for t, st, _ in states if tl.line_start[0] + 0.7 < t < tl.line_end[-1] - 0.7]
        rad = np.array([np.hypot(*(np.asarray(st.xy) - c)) for st in drawing])
        fractions[mode] = float(np.mean(rad < 0.8 * r))
        if mode == "timelapse":
            assert np.all(anim.motion.intensity == 1.0)  # every line gets the full gesture
            phases = {st.phase for st in drawing}
            assert {"tug", "carry", "wrap"} <= phases
            assert anim.fast_weight == 0.0
    assert fractions["timelapse"] > 0.1  # measured 0.16 (carry across the board)
    assert fractions["sweep"] < 0.02  # measured 0


def test_timelapse_commits_with_the_hand_at_the_pin(scene: SceneConfig) -> None:
    seq = _sequence(41)
    anim, tl, geo, _ = _run(scene, seq, 0.2, "timelapse")
    m = anim.motion
    for k in range(0, 40, 7):  # just before the commit the fingertip wraps the target pin
        st = m.state(float(m.line_end[k]) - 1e-3)
        pin = geo.pins_xy[seq[k + 1]]
        assert st.phase == "wrap" and st.line == k
        assert np.hypot(*(np.asarray(st.xy) - pin)) < 2.5 * scene.hands.wrap_radius_px
        assert anim.real_time(float(tl.line_end[k])) == pytest.approx(float(m.line_end[k]))


def test_timelapse_rests_and_outro(scene: SceneConfig) -> None:
    seq = _sequence(61)
    anim, tl, _, states = _run(
        scene, seq, 0.2, "timelapse", FATIGUE.model_copy(update={"rest_every_lines": 8})
    )
    resting = [st for _, st, _ in states if st.phase == "rest"]
    assert resting and all(st.pose == "rest" for st in resting)
    # the rest frames hold the hand still (tremor only)
    xy = np.array([st.xy for st in resting[:3]])
    assert np.hypot(*(xy - xy[0]).T).max() < 5.0
    phases = [st.phase for t, st, _ in states if t >= tl.line_end[-1]]
    order = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
    assert order == ["tie", "withdraw", "gone"]
    gone = [t for t, st, _ in states if not st.visible]
    assert gone and tl.duration_s - min(gone) >= 2.0 - 1 / FPS
    assert len(anim.knot_pins(tl.duration_s)) == 2
