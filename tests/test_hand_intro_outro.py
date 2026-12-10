import math
from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig, load_scene_config
from stringart.render.camera import CameraRig
from stringart.render.hand import (
    CLEAN_HOLD_S,
    KNOT_LOOPS,
    HandAnimator,
    load_hand_set,
)
from stringart.render.scene import scene_geometry

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
W, H, FPS = 1080, 1920, 30.0
SEQ = np.array([10, 110, 30, 140, 60, 170, 80])
INTRO, OUTRO, LINE_S = 2.0, 3.0, 0.6


@pytest.fixture(scope="module")
def scene() -> SceneConfig:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    return cfg.model_copy(
        update={
            "hands": cfg.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands", "fast_mode": "sweep"})
        }
    )


def _anim(scene: SceneConfig, **hands: object) -> tuple[HandAnimator, float]:
    geo = scene_geometry(scene, 200, PinNumbering())
    k = len(SEQ) - 1
    start = INTRO + LINE_S * np.arange(k)
    end = start + LINE_S
    duration = float(end[-1]) + OUTRO
    cfg = scene.hands.model_copy(update=hands)
    anim = HandAnimator(
        cfg, geo, (W, H), SEQ, start, end, sprites=load_hand_set(SET_DIR), intro_start=0.0, outro_end=duration
    )
    return anim, duration


def _run(anim: HandAnimator, duration: float):
    states, frames = [], []
    for f in range(int(round(duration * FPS))):
        t = f / FPS
        s = anim.samples(t, 1 / FPS)
        states.append((t, s[-1][0]))
        frame = np.zeros((H, W, 4), np.uint8)
        frame[..., 3] = 255
        anim.render_samples(frame, s)
        frames.append(int(frame[..., :3].astype(bool).sum()))
    return states, np.array(frames)


def test_intro_brings_the_hand_in_and_ties_a_knot(scene: SceneConfig) -> None:
    anim, _ = _anim(scene)
    m = anim.motion
    p0 = m.points[0]
    st0 = m.state(0.0)
    assert st0.phase == "enter" and np.hypot(*(np.array(st0.xy) - m.offstage)) < 3.0  # + tremor
    knot = [(t, m.state(t)) for t in np.linspace(0.0, INTRO - 1e-6, 400)]
    phases = [s.phase for _, s in knot]
    assert phases[0] == "enter" and phases[-1] == "knot" and "knot" in phases
    # the knot: loops round the first pin at the wrap radius, >= 2 full turns
    pts = np.array([s.xy for _, s in knot if s.phase == "knot"])
    r = np.hypot(*(pts - p0).T)
    assert np.allclose(r, anim.cfg.wrap_radius_px, atol=1.0)  # + steady hand tremor
    ang = np.unwrap(np.arctan2(pts[:, 1] - p0[1], pts[:, 0] - p0[0]))
    assert abs(ang[-1] - ang[0]) == pytest.approx(2 * np.pi * KNOT_LOOPS, rel=0.02)
    # and flows into the first line without a jump
    a, b = np.array(m.state(INTRO - 1e-6).xy), np.array(m.state(INTRO + 1e-6).xy)
    assert np.hypot(*(b - a)) < 0.5
    assert m.knot_pins(INTRO - 0.01) == [] and len(m.knot_pins(INTRO)) == 1


def test_outro_ties_off_leaves_and_keeps_a_clean_frame(scene: SceneConfig) -> None:
    anim, duration = _anim(scene)
    states, drawn = _run(anim, duration)
    m = anim.motion
    end_lines = float(m.line_end[-1])
    phases = [s.phase for t, s in states if t >= end_lines]
    order = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
    assert order == ["tie", "withdraw", "gone"]
    clean = [t for (t, s), n in zip(states, drawn, strict=True) if n == 0]
    assert clean, "the hand never leaves the frame"
    first_clean = min(t for t in clean if t > end_lines)
    assert all(n == 0 for (t, _), n in zip(states, drawn, strict=True) if t >= first_clean)
    assert duration - first_clean >= CLEAN_HOLD_S - 1 / FPS  # >= 2 s without the hand
    assert drawn[: int(INTRO * FPS)].max() > 0  # but the hand is in the intro
    # last pin gets its knot after the tie-off; thread cut before withdrawal
    assert len(m.knot_pins(duration)) == 2


def test_short_outro_still_leaves(scene: SceneConfig) -> None:
    geo = scene_geometry(scene, 200, PinNumbering())
    start = INTRO + LINE_S * np.arange(len(SEQ) - 1)
    end = start + LINE_S
    with pytest.warns(UserWarning, match="outro_s"):
        anim = HandAnimator(
            scene.hands, geo, (W, H), SEQ, start, end, sprites=load_hand_set(SET_DIR), intro_start=0.0,
            outro_end=float(end[-1]) + 1.0,
        )  # fmt: skip
    t2, tt, tw = anim.motion.outro
    assert tt == t2 and tw - tt == pytest.approx(0.3)  # no tie, quick withdrawal
    with pytest.warns(UserWarning, match="outro_s"):
        tiny = HandAnimator(
            scene.hands, geo, (W, H), SEQ, start, end, sprites=load_hand_set(SET_DIR), intro_start=0.0,
            outro_end=float(end[-1]) + 0.2,
        )  # fmt: skip
    assert tiny.motion.outro[2] < float(end[-1]) + 0.2  # gone before the last frame


def test_camera_intro_focuses_the_first_pin(scene: SceneConfig) -> None:
    geo = scene_geometry(scene, 200, PinNumbering())
    pin = int(SEQ[0])
    focus = math.degrees(geo.angles[pin]) - scene.camera.intro_pan_deg / 2
    rig = CameraRig(scene, geo, 2.0, 10.0, 13.0, focus_deg=focus)
    pin_xy = geo.pins_xy[pin]
    for t in (0.0, 0.5, 0.99):  # during the hold the pin stays well inside the zoomed view
        v = rig.view(t)
        half = (W / 2 / v.zoom, H / 2 / v.zoom)
        assert abs(pin_xy[0] - v.cx) < 0.8 * half[0] and abs(pin_xy[1] - v.cy) < 0.8 * half[1]
    assert CameraRig(scene, geo, 2.0, 10.0, 13.0).focus_deg == scene.camera.intro_focus_deg


def test_support_hand_keeps_its_distance(scene: SceneConfig) -> None:
    with pytest.raises(ValueError, match="shoulder_anchors.left"):
        _anim(scene, support_hand=True)
    anchors = {"right": (1340.0, 1900.0), "left": (-260.0, 1900.0)}
    anim, duration = _anim(scene, support_hand=True, shoulder_anchors=anchors, support_min_dist_px=300.0)
    pos, gaps = [], []
    for f in range(int(round(duration * FPS))):
        t = f / FPS
        s = anim.samples(t, 1 / FPS)
        xy, _, pl, visible = anim._support_state
        assert pl.side == "left"
        if visible and anim.motion.exit_progress(t) == 0.0:  # resting / relocating (not leaving)
            pos.append(xy)
            gaps.append(np.hypot(*(np.asarray(s[-1][0].xy) - xy)))
    pos = np.array(pos)
    step = np.hypot(*np.diff(pos, axis=0).T)
    assert step.max() < 60  # moves smoothly (eased), never teleports
    assert np.mean(np.array(gaps) >= 300.0) > 0.9  # mostly out of the working hand's way
    assert not anim._support_state[3]  # gone with the working hand at the end


def test_no_jump_at_any_phase_boundary_with_tremor(scene: SceneConfig) -> None:
    anim, duration = _anim(scene)
    m = anim.motion
    bounds = [m.intro[1], m.intro[2], *m.outro]
    for k in range(m.k):
        g = m.gesture(k)
        bounds += [g.t_tug, g.t_carry, g.t1]
    for tb in bounds:
        a, b = np.array(m.state(tb - 1e-5).xy), np.array(m.state(tb + 1e-5).xy)
        if m.state(tb + 1e-5).visible:
            assert np.hypot(*(b - a)) < 0.3, tb


@pytest.mark.slow
def test_cli_render_with_intro_outro_and_support_hand(tmp_path: Path) -> None:
    import yaml
    from PIL import Image
    from test_hand_thread import _scene
    from typer.testing import CliRunner

    from stringart.cli import app
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    data = _scene().model_dump(mode="json")
    data["hands"]["support_hand"] = True
    data["hands"]["shoulder_anchors"] = {"right": [400.0, 320.0], "left": [-80.0, 320.0]}
    data["camera"] = {"intro_zoom": 2.0, "intro_pan": True}
    data["timing"].update({"intro_s": 1.5, "outro_s": 2.5, "target_duration_s": 7})
    scene = tmp_path / "scene.yaml"
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=30, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq_file = generate_from_image(img, cfg, tmp_path).paths.json
    out = tmp_path / "clip.mp4"
    r = CliRunner().invoke(app, ["render", str(seq_file), "-s", str(scene), "-o", str(out), "-q"])
    assert r.exit_code == 0, r.output
    assert out.stat().st_size > 1000


def _fast_anim(scene: SceneConfig, intro: float, line_s: float, n_lines: int, outro: float, **hands: object):
    geo = scene_geometry(scene, 200, PinNumbering())
    rng = np.random.default_rng(1)
    seq = [0]
    while len(seq) < n_lines + 1:
        p = int(rng.integers(200))
        if min(abs(p - seq[-1]), 200 - abs(p - seq[-1])) > 15:
            seq.append(p)
    start = intro + line_s * np.arange(n_lines)
    end = start + line_s
    duration = float(end[-1]) + outro
    cfg = scene.hands.model_copy(update=hands)
    anim = HandAnimator(
        cfg, geo, (W, H), np.array(seq), start, end, sprites=load_hand_set(SET_DIR), intro_start=0.0,
        outro_end=duration,
    )  # fmt: skip
    return anim, geo, duration


def test_first_frame_never_starts_at_the_board_center(scene: SceneConfig) -> None:
    anim, geo, _ = _fast_anim(scene, intro=0.3, line_s=1 / 200, n_lines=400, outro=3.0)
    st, _ = anim.place(0.0)
    assert np.hypot(*(np.array(st.xy) - geo.center)) > 0.8 * geo.pin_circle_radius
    assert st.phase == "before"


def test_fast_lines_to_the_end_still_tie_off_and_cut(scene: SceneConfig) -> None:
    anim, geo, duration = _fast_anim(scene, intro=2.0, line_s=1 / 200, n_lines=600, outro=3.0)
    m = anim.motion
    t2, tt, tw = m.outro
    last = m.points[-1]
    seen = {}
    for f in range(int(round(duration * FPS))):
        t = f / FPS
        st = anim.samples(t, 1 / FPS)[-1][0]
        if t >= t2:
            seen.setdefault(st.phase, []).append((t, st))
    assert "fast" not in seen and set(seen) <= {"tie", "withdraw", "gone"}
    mid_tie = [s for t, s in seen["tie"] if t >= (t2 + tt) / 2]
    assert mid_tie and all(np.hypot(*(np.array(s.xy) - last)) < 4 * anim.cfg.wrap_radius_px for s in mid_tie)


def test_switched_hand_leaves_towards_its_own_shoulder(scene: SceneConfig) -> None:
    anchors = {"right": (1340.0, 1900.0), "left": (-260.0, 1900.0)}
    geo = scene_geometry(scene, 200, PinNumbering())
    # end on the left half of the board: the left hand takes over
    left_pins = [int(i) for i in np.argsort(geo.pins_xy[:, 0])[:30]]
    seq = np.array([0, 100, left_pins[0], left_pins[15], left_pins[5], left_pins[25], left_pins[10]])
    start = 2.0 + 0.6 * np.arange(len(seq) - 1)
    end = start + 0.6
    duration = float(end[-1]) + 3.0
    cfg = scene.hands.model_copy(update={"switch_hands": True, "shoulder_anchors": anchors})
    anim = HandAnimator(
        cfg, geo, (W, H), seq, start, end, sprites=load_hand_set(SET_DIR), intro_start=0.0, outro_end=duration
    )
    track = []
    for f in range(int(round(duration * FPS))):
        t = f / FPS
        st, pl = anim.samples(t, 1 / FPS)[-1]
        if st.phase == "withdraw":
            track.append((pl.side, st.xy))
    assert track and all(side == "left" for side, _ in track)
    xs = [xy[0] for _, xy in track]
    assert xs[-1] < xs[0] and xs[-1] < 0  # out through the left, towards the left shoulder


def test_support_hand_and_switch_hands_are_exclusive() -> None:
    from stringart.config import HandsConfig

    with pytest.raises(ValueError, match="switch_hands"):
        HandsConfig(support_hand=True, switch_hands=True)


def test_feed_and_micro_pause(scene: SceneConfig) -> None:
    from stringart.render.hand import HandMotion

    geo = scene_geometry(scene, 200, PinNumbering())
    seq = np.array([0, 100, 20, 120, 40, 140, 60, 160, 80, 180, 30, 130, 50])
    start = np.arange(len(seq) - 1) * 1.0
    cfg = scene.hands.model_copy(update={"feed_every_lines": 4})
    m = HandMotion(cfg, geo, seq, start, start + 1.0, noise=False, spool_xy=cfg.spool_anchor)
    feeding = [k for k in range(m.k) if m.gesture(k).feeding]
    assert feeding == [4, 8]
    g = m.gesture(4)
    p0, p1 = g.bez[0], g.bez[1]
    to_spool = np.asarray(cfg.spool_anchor) - p0
    assert np.dot((p1 - p0) / np.linalg.norm(p1 - p0), to_spool / np.linalg.norm(to_spool)) > 0.99
    paused = [k for k in range(m.k) if m.pause[k] > 0]
    assert paused, "seeded micro pauses expected"
    g = m.gesture(paused[0])
    hold = np.array([m.state(t).xy for t in np.linspace(g.t_tug + 1e-4, g.t_move - 1e-4, 5)])
    assert np.ptp(hold, axis=0).max() < 1e-9  # the hand rests during the pause
    assert HandMotion(scene.hands, geo, seq, start, start + 1.0).gesture(4).feeding is False  # off by default
