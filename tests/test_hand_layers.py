"""Reach levels and finger frames of the layered (v3) hand set (task 5.9, docs/09 §B.2)."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig, load_scene_config
from stringart.render.hand import (
    ARM_CROSSFADE_S,
    DEFAULT_SEQUENCES,
    HandMotion,
    HandPlacement,
    HandRig,
    HandSpriteSet,
    apply_affine,
    load_hand_set,
    wrap_deg,
)
from stringart.render.scene import scene_geometry

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
PRESETS = ("topdown_wood_vertical", "topdown_wood_landscape", "horizontal_wood", "minimal_bg")
MAX_STRETCH_PX = 40.0  # acceptance: arm extended by repeated rows, visible in the frame
SEQ = np.array([0, 97, 14, 120, 40, 160, 75, 190, 3, 110, 55])


def _scene(name: str = "topdown_wood_vertical") -> SceneConfig:
    cfg = load_scene_config(ROOT / "configs" / "scene" / f"{name}.yaml")
    return cfg.model_copy(
        update={"hands": cfg.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands"})}
    )


@pytest.fixture(scope="module")
def hands() -> HandSpriteSet:
    return load_hand_set(SET_DIR)


def _rig(scene: SceneConfig, **hands: object) -> HandRig:
    cfg = scene.hands.model_copy(update=hands)
    geo = scene_geometry(scene, 200, PinNumbering())
    return HandRig(cfg, geo, (scene.output.width, scene.output.height), sprites=load_hand_set(SET_DIR))


def _arm_matrix(rig: HandRig, p: HandPlacement) -> np.ndarray:
    assert p.arm is not None
    return rig.arm_world(p, p.arm)


def _visible_stretch(rig: HandRig, p: HandPlacement) -> float:
    """Length of the repeated-row extension past the arm layer's bottom edge inside the frame."""
    m = _arm_matrix(rig, p)
    assert p.arm is not None
    a = np.array(apply_affine(m, rig.arm_sprite(p.side, p.arm).arm_exit))
    d = np.array([m[0, 1], m[1, 1]])
    d /= np.hypot(*d)
    if not (0 <= a[0] < rig.w and 0 <= a[1] < rig.h):
        return 0.0
    ts = [((lim if d[k] > 0 else 0) - a[k]) / d[k] for k, lim in ((0, rig.w), (1, rig.h)) if abs(d[k]) > 1e-9]
    return float(min(ts))


def test_layered_set_has_reach_levels_and_frames(hands: HandSpriteSet) -> None:
    assert hands.layered and len(hands.arms) == 5
    assert len(hands.sequences["wrap"]) >= 6 and len(hands.sequences["tug"]) >= 4
    assert hands.sequences["wrap"][0] == "wrap_a" and hands.sequences["wrap"][-1] == "wrap_b"
    assert hands.sequences["tug"][0] == "pinch" and hands.sequences["tug"][-1] == "tug"
    for arm in hands.arms.values():
        # the upper arm leaves through the bottom edge as one cross-section
        cols = np.nonzero(arm.image[-1, :, 3] > 128)[0]
        assert len(cols) > 20 and not (np.diff(cols) > 1).any(), arm.name
        assert abs(cols.mean() - arm.arm_exit[0]) < 1.0
        assert arm.shoulder[1] > arm.image.shape[0] - 1  # the shoulder joint lies past the cut
        assert arm.relight is not None
    # left hand: mirrored arms with the light mirrored too
    left = hands.left()
    r, lt = hands.arms["arm_2"], left.arms["arm_2"]
    assert np.array_equal(lt.image, r.image[:, ::-1])
    assert lt.light_dir[0] == pytest.approx(-r.light_dir[0])


def test_reach_grows_as_the_elbow_straightens() -> None:
    rig = _rig(_scene())
    arms = sorted(rig.sprites.arms.values(), key=lambda a: -a.bend_deg)
    reach = [rig.arm_geometry("right", a.name)[0] for a in arms]
    assert all(b > a for a, b in zip(reach, reach[1:], strict=False))
    # straight arm: fingertip -> shoulder about 8 hand widths (adult: ~70 cm vs ~9 cm)
    hand_w = rig.sprites.poses["rest"].hand_width_px * rig.base_scale
    assert 6.5 < reach[-1] / hand_w < 9.0


@pytest.mark.parametrize("name", PRESETS)
def test_arm_is_hardly_stretched_on_any_pin(name: str) -> None:
    """Acceptance (task 5.9): the visible repeated-row extension stays <= MAX_STRETCH_PX."""
    scene = _scene(name)
    rig = _rig(scene)
    side = scene.hands.handedness
    worst = 0.0
    for xy in rig.geometry.pins_xy:
        rig.reset()
        p = rig.place(tuple(xy), 0.0, pose=rig.carry_pose(side, tuple(xy)), side=side)
        worst = max(worst, _visible_stretch(rig, p))
    assert worst <= MAX_STRETCH_PX


def test_hand_layer_sits_on_the_arm_for_every_pose() -> None:
    rig = _rig(_scene())
    xy = tuple(rig.geometry.pins_xy[60])
    pl = rig.place(xy, 0.0)
    assert pl.arm is not None
    for pose in rig.sprites.poses:
        p = rig.with_pose(pl, pose)
        spr = rig.sprite("right", pose)
        arm = rig.arm_sprite("right", p.arm)
        m = _arm_matrix(rig, p)
        for key in ("wrist", "elbow"):  # sub-pixel: each pose is resized on its own pixel grid
            a = apply_affine(m, getattr(arm, key))
            h = apply_affine(p.matrix, getattr(spr, key))
            assert math.dist(a, h) < 0.5, (pose, key)
        # same arm for every pose: the arm layer does not move with the hand pose
        assert np.array_equal(m, _arm_matrix(rig, pl))


def test_shoulder_lies_towards_the_anchor() -> None:
    scene = _scene()
    rig = _rig(scene)
    for k in range(0, 200, 25):
        rig.reset()
        xy = tuple(rig.geometry.pins_xy[k])
        p = rig.place(xy, 0.0, pose="rest")
        sx, sy = rig.shoulder("right", xy, p.scale)  # pushed back on the nearest pins
        assert p.arm is not None
        sh = apply_affine(_arm_matrix(rig, p), rig.arm_sprite("right", p.arm).shoulder)
        tip = apply_affine(p.matrix, rig.sprite("right", "rest").fingertip)
        a = math.degrees(math.atan2(sh[1] - tip[1], sh[0] - tip[0]))
        b = math.degrees(math.atan2(sy - xy[1], sx - xy[0]))
        assert abs(wrap_deg(a - b)) < 0.05
        # the chosen level reaches the anchor unless even the straight arm is too short
        reach = math.dist(sh, tip)
        longest = max(rig.arm_geometry("right", a)[0] for a in rig.sprites.arms) * p.scale
        assert reach >= math.dist((sx, sy), xy) - 1e-6 or reach == pytest.approx(longest)


def test_reach_level_changes_with_hysteresis_and_crossfade() -> None:
    scene = _scene()
    rig = _rig(scene)
    sx, sy = scene.hands.shoulder_anchors["right"]
    c = np.asarray(rig.geometry.center)
    u = (c - (sx, sy)) / np.hypot(*(c - (sx, sy)))
    fps = 30.0
    seen, blends = [], []
    # fingertip moving away from the shoulder, then back
    ds = np.concatenate([np.linspace(500, 1100, 90), np.linspace(1100, 500, 90)])
    for f, d in enumerate(ds):
        p = rig.place((sx + u[0] * d, sy + u[1] * d), f / fps)
        seen.append(p.arm)
        if p.arm_from is not None:
            blends.append(p.arm_blend)
            assert 0.0 <= p.arm_blend < 1.0
    names = sorted(rig.sprites.arms, key=lambda a: rig.arm_geometry("right", a)[0])
    idx = [names.index(a) for a in seen]
    assert all(b >= a for a, b in zip(idx[:90], idx[1:90], strict=False))  # straightens going out
    assert all(b <= a for a, b in zip(idx[90:], idx[91:], strict=False))  # bends coming back
    assert len(set(idx)) >= 3
    changes = int(np.count_nonzero(np.diff(idx)))
    assert changes <= 2 * (len(names) - 1)  # no flicker between neighbouring levels
    assert blends and len(blends) <= changes * (ARM_CROSSFADE_S * fps + 1)


def test_draw_composites_the_hand_over_the_arm() -> None:
    scene = _scene()
    rig = _rig(scene, relight=False)
    w, h = scene.output.width, scene.output.height
    frame = np.zeros((h, w, 4), np.uint8)
    frame[..., 3] = 255
    xy = tuple(rig.geometry.pins_xy[100])
    p = rig.place(xy, 0.0)
    rig.render(frame, p)
    lum = frame[..., :3].max(axis=2)
    assert p.arm is not None
    m = _arm_matrix(rig, p)
    arm = rig.arm_sprite("right", p.arm)
    for key in ("elbow", "wrist"):  # skin at the elbow (arm layer) and the wrist (both)
        x, y = (int(round(v)) for v in apply_affine(m, getattr(arm, key)))
        if 0 <= x < w and 0 <= y < h:
            assert lum[y, x] > 80, key
    # the hand layer alone does not reach the elbow
    only_hand = np.zeros_like(frame)
    only_hand[..., 3] = 255
    rig_plain = _rig(scene, relight=False)
    rig_plain.layered = False  # draw without the arm layers
    rig_plain.draw(only_hand, [(replace(p, arm=None), 1.0)])
    x, y = (int(round(v)) for v in apply_affine(m, arm.elbow))
    if 0 <= x < w and 0 <= y < h:
        assert only_hand[y, x, :3].max() < 20


def test_relit_arm_matches_the_sprite_at_the_original_light() -> None:
    rig = _rig(_scene())
    spr = rig.arm_sprite("right", "arm_2")
    assert spr.relight is not None
    arm = rig.sprites.arms["arm_2"]
    lit = spr.relight.render(arm.light_dir)
    on = spr.image[..., 3] > 0
    assert np.abs(lit.astype(int) - spr.image.astype(int))[on].mean() < 1.0


def _motion(sequences: dict[str, tuple[str, ...]] | None, dur: float = 1.0) -> HandMotion:
    scene = _scene()
    geo = scene_geometry(scene, 200, PinNumbering())
    start = 0.5 + dur * np.arange(len(SEQ) - 1)
    return HandMotion(scene.hands, geo, SEQ, start, start + dur, noise=False, sequences=sequences)


def test_wrap_and_tug_step_through_their_frames(hands: HandSpriteSet) -> None:
    m = _motion(hands.sequences)
    wrap, tug = hands.sequences["wrap"], hands.sequences["tug"]
    g = m.gesture(3)
    ts = np.linspace(g.t_carry + 1e-4, g.t1 - 1e-4, 300)
    poses = [m.state(t).pose for t in ts]
    order = [p for i, p in enumerate(poses) if i == 0 or p != poses[i - 1]]
    assert order == list(wrap)
    ts = np.linspace(g.t0 + 1e-4, g.t_tug - 1e-4, 300)
    poses = [m.state(t).pose for t in ts]
    order = [p for i, p in enumerate(poses) if i == 0 or p != poses[i - 1]]
    # the wrist cocks back to the peak and relaxes again
    assert order == [*tug, *tug[-2::-1]]
    # every frame change is cross-faded from the previous frame (no pop)
    for i in range(1, len(ts)):
        st = m.state(ts[i])
        if poses[i] != poses[i - 1]:
            assert st.prev_pose == poses[i - 1] and st.blend < 0.5


def test_default_sequences_keep_the_old_two_pose_wrap() -> None:
    m = _motion(None)
    assert m.sequences == DEFAULT_SEQUENCES
    g = m.gesture(2)
    mid = (g.t_carry + g.t1) / 2
    assert m.state(g.t_carry + 0.25 * (mid - g.t_carry)).pose == "wrap_a"
    assert m.state(mid + 0.25 * (g.t1 - mid)).pose == "wrap_b"
    assert m.state(g.t0 + 0.5 * (g.t_tug - g.t0)).pose == "tug"
