import math
from pathlib import Path

import numpy as np
import pytest

from stringart.config import HandsConfig, PinNumbering, SceneConfig, load_scene_config
from stringart.render.hand import (
    AngleFilter,
    HandRig,
    HandSelector,
    apply_affine,
    load_hand_set,
    placement_matrix,
    wrap_deg,
)
from stringart.render.scene import scene_geometry

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"


@pytest.fixture(scope="module")
def scene() -> SceneConfig:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    return cfg.model_copy(
        update={"hands": cfg.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands"})}
    )


def _rig(scene: SceneConfig, **hands: object) -> HandRig:
    cfg = scene.hands.model_copy(update=hands)
    geo = scene_geometry(scene, 200, PinNumbering())
    return HandRig(cfg, geo, (scene.output.width, scene.output.height), sprites=load_hand_set(SET_DIR))


def _arm_angle_error(rig: HandRig, pl) -> float:
    """Angle between the drawn arm and the fingertip -> shoulder direction. One-piece sprites: the
    wrist -> arm-exit direction (the arm is anchored on the shared forearm, docs/04 §5.3); layered
    sets: the reference pose's fingertip -> the reach level's shoulder (task 5.9)."""
    spr = rig.sprite(pl.side, pl.pose)
    sx, sy = rig.shoulder(pl.side, pl.fingertip, pl.scale)
    if pl.arm is not None:
        ref = rig.with_pose(pl, "rest")
        arm = rig.arm_sprite(pl.side, pl.arm)
        m = rig.arm_world(pl, pl.arm)
        wr, ex = (
            apply_affine(ref.matrix, rig.sprite(pl.side, "rest").fingertip),
            apply_affine(m, arm.shoulder),
        )
    else:
        ex, wr = apply_affine(pl.matrix, spr.arm_exit), apply_affine(pl.matrix, spr.wrist)
    a = math.degrees(math.atan2(ex[1] - wr[1], ex[0] - wr[0]))
    b = math.degrees(math.atan2(sy - pl.fingertip[1], sx - pl.fingertip[0]))
    return abs(wrap_deg(a - b))


def test_angle_filter_rate_limit_and_short_way() -> None:
    f = AngleFilter(240.0, smooth_s=0.0)
    assert f.update(170.0, 0.0) == pytest.approx(170.0)
    # target jumps across +-180: must turn 20 deg the short way, not 340 deg
    v = f.update(-170.0, 1 / 30)
    assert wrap_deg(v - 170.0) == pytest.approx(8.0)  # 240 deg/s * 1/30 s
    vals = [f.update(-170.0, (i + 2) / 30) for i in range(10)]
    assert vals[-1] == pytest.approx(-170.0)
    steps = np.abs([wrap_deg(b - a) for a, b in zip([v, *vals], vals, strict=False)])
    assert steps.max() <= 8.0 + 1e-9
    f.reset()
    assert f.update(42.0, 5.0) == 42.0  # snaps after reset


def test_placement_matrix_keeps_the_fingertip() -> None:
    m = placement_matrix((10.0, 20.0), (500.0, 600.0), 37.0, 0.8)
    assert apply_affine(m, (10.0, 20.0)) == pytest.approx((500.0, 600.0))
    # +angle rotates image-space atan2 angles by +angle, scale is uniform
    p = apply_affine(m, (11.0, 20.0))
    assert math.degrees(math.atan2(p[1] - 600, p[0] - 500)) == pytest.approx(37.0)
    assert math.hypot(p[0] - 500, p[1] - 600) == pytest.approx(0.8)


def test_hand_points_at_the_shoulder_with_the_fingertip_on_target(scene: SceneConfig) -> None:
    rig = _rig(scene)
    geo = rig.geometry
    for i, k in enumerate(range(0, 200, 13)):
        rig.reset()
        xy = tuple(geo.pins_xy[k])
        pl = rig.place(xy, float(i))
        spr = rig.sprite("right", "pinch")
        assert apply_affine(pl.matrix, spr.fingertip) == pytest.approx(xy, abs=1e-6)
        assert _arm_angle_error(rig, pl) < 0.05
    # size: hand width = scale * board diameter (x reach scale 0.95..1.05)
    spr = rig.sprite("right", "rest")
    width = load_hand_set(SET_DIR).poses["rest"].hand_width_px * rig.base_scale
    assert width == pytest.approx(scene.hands.scale * 2 * geo.outer_radius)
    assert spr.image.dtype == np.uint8 and not spr.image.flags.writeable


def test_turn_rate_never_exceeds_the_limit(scene: SceneConfig) -> None:
    rig = _rig(scene, max_turn_deg_s=240.0)
    geo = rig.geometry
    fps = 30.0
    # fingertip teleports between opposite pins every frame: worst case for the arm angle
    angles = []
    for f in range(120):
        k = 0 if f % 2 == 0 else 100
        pl = rig.place(tuple(geo.pins_xy[(k + f) % 200]), f / fps)
        angles.append(pl.angle_deg)
    steps = np.abs([wrap_deg(b - a) for a, b in zip(angles, angles[1:], strict=False)])
    assert steps.max() <= 240.0 / fps + 1e-9
    # slow sweep along the rim: the arm keeps pointing at the shoulder within a few degrees
    rig.reset()
    errs = []
    for f in range(300):
        xy = tuple(geo.pins_xy[(f // 3) % 200])
        pl = rig.place(xy, f / fps)
        if f > 10:
            errs.append(_arm_angle_error(rig, pl))
    assert max(errs) < 5.0


def test_arm_reaches_the_frame_edge(scene: SceneConfig) -> None:
    rig = _rig(scene)
    geo = rig.geometry
    w, h = scene.output.width, scene.output.height
    for k in (0, 50, 100, 150):
        rig.reset()
        frame = np.zeros((h, w, 4), np.uint8)
        frame[..., 3] = 255
        xy = tuple(geo.pins_xy[k])
        pl = rig.place(xy, 0.0)
        rig.render(frame, pl)
        lum = frame[..., :3].max(axis=2)
        assert (
            lum[int(round(xy[1])), int(round(xy[0]))] > 0
            or lum[
                int(round(xy[1])) - 6 : int(round(xy[1])) + 7, int(round(xy[0])) - 6 : int(round(xy[0])) + 7
            ].max()
            > 100
        )
        # walk from the arm exit along the extended upper arm (sprite +y): skin up to the frame border
        if pl.arm is not None:  # layered: the reach level's upper arm cut
            m = rig.arm_world(pl, pl.arm)
            exit_xy = rig.arm_sprite("right", pl.arm).arm_exit
        else:
            m, exit_xy = pl.matrix, rig.sprite("right", "pinch").arm_exit
        d = np.array([m[0, 1], m[1, 1]])
        d /= np.linalg.norm(d)
        start = np.array(apply_affine(m, exit_xy))
        covered = []
        p = start.copy()
        while 0 <= p[0] < w and 0 <= p[1] < h:
            covered.append(lum[int(p[1]), int(p[0])] > 60)
            p += d * 4
        # (no samples: the arm already leaves the frame inside the sprite itself)
        assert not covered or np.mean(covered) > 0.95, k


def test_reach_scale_lift_and_pose(scene: SceneConfig) -> None:
    rig = _rig(scene)
    geo = rig.geometry
    sx, sy = rig.cfg.shoulder_anchors["right"]
    d = np.hypot(geo.pins_xy[:, 0] - sx, geo.pins_xy[:, 1] - sy)
    near, far = tuple(geo.pins_xy[int(d.argmin())]), tuple(geo.pins_xy[int(d.argmax())])
    assert rig.reach("right", near) == 0.0 and rig.reach("right", far) == 1.0
    assert rig.place(near, 0.0).scale == pytest.approx(0.95)
    assert rig.place(far, 1.0).scale == pytest.approx(1.05)
    assert rig.place(far, 2.0, height=1.0).scale == pytest.approx(1.05 * 1.04)
    assert rig.carry_pose("right", far) == "pinch_reach"
    # a point with reach 0.65 (inside the 0.60-0.70 hysteresis band)
    u = np.array(far) - np.array([sx, sy])
    lo, hi = d.min(), d.max()
    band = tuple(np.array([sx, sy]) + u / np.linalg.norm(u) * (lo + 0.65 * (hi - lo)))
    assert rig.reach("right", band) == pytest.approx(0.65)
    assert rig.carry_pose("right", band) == "pinch_reach"  # hysteresis: stays reaching ...
    assert rig.carry_pose("right", near) == "pinch"  # ... until clearly near again


def test_hand_selection_and_left_hand(scene: SceneConfig) -> None:
    geo = scene_geometry(scene, 200, PinNumbering())
    cx, r = geo.center[0], geo.pin_circle_radius
    fixed = HandSelector(scene.hands, geo)
    assert fixed.update((cx - r, 0)) == "right"  # no switching by default
    sel = HandSelector(scene.hands.model_copy(update={"switch_hands": True}), geo)
    assert sel.update((cx - 0.2 * r, 0)) == "right"  # inside the hysteresis band (sin 20deg ~ 0.34)
    assert sel.update((cx - 0.5 * r, 0)) == "left"
    assert sel.update((cx + 0.2 * r, 0)) == "left"
    assert sel.update((cx + 0.5 * r, 0), allow_switch=False) == "left"
    assert sel.update((cx + 0.5 * r, 0)) == "right"

    with pytest.raises(ValueError, match="left"):
        _rig(scene, switch_hands=True)  # the preset only has a right shoulder anchor
    anchors = {"right": (1340.0, 1900.0), "left": (-260.0, 1900.0)}
    rig = _rig(scene, handedness="left", shoulder_anchors=anchors)
    xy = tuple(geo.pins_xy[60])
    pl = rig.place(xy, 0.0)
    assert pl.side == "left" and _arm_angle_error(rig, pl) < 0.05
    right = rig.sprite("right", "pinch")
    left = rig.sprite("left", "pinch")
    assert np.array_equal(left.image, right.image[:, ::-1])


def test_hands_config_defaults_for_placement() -> None:
    h = HandsConfig()
    assert h.max_turn_deg_s == 240.0 and h.scale == 0.15 and set(h.shoulder_anchors) == {"left", "right"}


def test_pose_change_keeps_the_arm(scene: SceneConfig) -> None:
    """All poses share one arm: switching pose moves only the hand, the arm stays put."""
    rig = _rig(scene)
    xy = tuple(rig.geometry.pins_xy[60])
    a = rig.place(xy, 0.0, pose="wrap_a")
    b = rig.with_pose(a, "wrap_b")
    assert a.angle_deg == b.angle_deg and a.anchor == b.anchor
    sa, sb = rig.sprite("right", "wrap_a"), rig.sprite("right", "wrap_b")
    wa, wb = apply_affine(a.matrix, sa.wrist), apply_affine(b.matrix, sb.wrist)
    assert math.dist(wa, wb) < 1.0
    # cross-fading: the blended fingertip stays on the target, the end pose lands exactly on it
    mid = rig.place(xy, 1 / 30, pose="wrap_b", blend_from="wrap_a", blend=0.5)
    fa = apply_affine(mid.matrix, sb.fingertip)
    fb = apply_affine(rig.with_pose(mid, "wrap_a").matrix, sa.fingertip)
    assert ((fa[0] + fb[0]) / 2, (fa[1] + fb[1]) / 2) == pytest.approx(xy, abs=1e-6)
    end = rig.place(xy, 2 / 30, pose="wrap_b", blend_from="wrap_a", blend=1.0)
    assert apply_affine(end.matrix, sb.fingertip) == pytest.approx(xy, abs=1e-6)
