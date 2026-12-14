"""Hand in 3/4 tilted views (task 5.10): tilted sprite set, placement through the table homography."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig, load_scene_config
from stringart.render.hand import REQUIRED_POSES, HandAssetError, HandRig
from stringart.render.hand_tilt import (
    ARM_ANCHORS,
    ARM_KEY,
    HAND_ANCHORS,
    VIEW_CROSSFADE_S,
    VIEW_HYSTERESIS_DEG,
    TiltHandSet,
)
from stringart.render.scene import scene_geometry
from stringart.render.view import TiltView, apply_h, to3

PRESET = Path("configs/scene/tilted_wood_34.yaml")
MODEL_DIR = Path("assets/hands/young_female")
PINS = range(0, 200, 8)


@pytest.fixture(scope="module")
def scene() -> tuple[SceneConfig, TiltView, SceneConfig, object]:
    cfg = load_scene_config(PRESET)
    view = TiltView.from_scene(cfg)
    plane = view.plane_scene(cfg)
    geo = scene_geometry(plane, 200, PinNumbering(), 600)
    return cfg, view, plane, geo


def _rig(scene, **hands) -> HandRig:
    _, view, plane, geo = scene
    cfg = plane.hands.model_copy(update=hands)
    return HandRig(cfg, geo, (plane.output.width, plane.output.height), view=view)


def _placed(rig: HandRig, xy, pose: str = "pinch"):
    pl = None
    for k in range(30):  # let the angle filter settle
        pl = rig.place(tuple(xy), k / 30.0, pose=pose)
    return pl


def test_tilted_set_loads() -> None:
    ts = TiltHandSet.find(MODEL_DIR, 35.0)
    assert ts.tilt_deg == 35.0
    assert len(ts.views) == 12
    assert sorted(v.azimuth_deg for v in ts.views) == pytest.approx([30.0 * k for k in range(12)])
    for v in ts.views:
        assert set(REQUIRED_POSES) <= set(v.sprites.poses)
        assert len(v.sprites.arms) == 5
        assert set(v.ground) == set(v.sprites.poses) | {ARM_KEY + a for a in v.sprites.arms}
        assert not v.sprites.relightable  # the light is baked relative to the camera


def test_find_nearest_tilt_or_fail() -> None:
    assert TiltHandSet.find(MODEL_DIR, 30.0).tilt_deg == 35.0
    with pytest.raises(HandAssetError, match="tilt"):
        TiltHandSet.find(MODEL_DIR, 55.0)


def test_ground_affine_is_a_tilted_projection() -> None:
    """On the table plane, the tilted sprite is the top-down one turned and squashed by cos(tilt)."""
    ts = TiltHandSet.find(MODEL_DIR, 35.0)
    for v in ts.views:
        for g in v.ground.values():
            s = np.linalg.svd(g[:2, :2], compute_uv=False)
            assert s[1] / s[0] == pytest.approx(math.cos(math.radians(35.0)), abs=0.005)


@pytest.mark.parametrize("side", ["right", "left"])
def test_fingertip_exactly_on_the_pin(scene, side: str) -> None:
    _, view, plane, geo = scene
    if side == "left":
        cx = plane.board.center[0]
        sx, sy = plane.hands.shoulder_anchors["right"]
        rig = _rig(scene, handedness="left", shoulder_anchors={"left": (2 * cx - sx, sy)})
    else:
        rig = _rig(scene)
    for i in PINS:
        rig.reset()
        pl = _placed(rig, geo.pins_xy[i])
        hands, _ = rig.tilt.matrices(pl, view.H)
        spr = rig.tilt.prepared(side, pl.pose, pl.view[0])
        tip = apply_h(hands[0][1], [spr.anchors["fingertip"]])[0]
        np.testing.assert_allclose(tip, view.project([geo.pins_xy[i]])[0], atol=0.5)


def test_layers_join_and_raised_parts_in_perspective(scene) -> None:
    """Hand and arm layers share the forearm (< 1 px); the raised anchors (wrist ~8 cm, shoulder ~15 cm
    above the table) land near their true perspective projection."""
    _, view, _, geo = scene
    rig = _rig(scene)
    td = rig.tilt
    join, hand_err, arm_err = [], [], []
    for i in PINS:
        rig.reset()
        pl = _placed(rig, geo.pins_xy[i])
        hands, arms = td.matrices(pl, view.H)
        k = pl.view[0]
        spr, arm = td.prepared("right", pl.pose, k), td.prepared("right", ARM_KEY + pl.arm, k)
        mh, ma = hands[0][1], arms[0][1]
        hw = apply_h(mh, [spr.anchors["wrist"], spr.anchors["elbow"]])
        aw = apply_h(ma, [arm.anchors["wrist"], arm.anchors["elbow"]])
        join.append(np.hypot(*(hw - aw).T).max())
        s0, a0 = rig.sprite("right", pl.pose, 0), rig.arm_sprite("right", pl.arm, 0)
        true_h, tip = td._true_anchors(
            "right", pl.pose, to3(pl.matrix), {n: getattr(s0, n) for n in HAND_ANCHORS}, 0.0
        )
        true_a, _ = td._true_anchors(
            "right",
            ARM_KEY + pl.arm,
            to3(rig.arm_world(pl, pl.arm)),
            {n: getattr(a0, n) for n in ARM_ANCHORS},
            tip,
        )
        got_h = apply_h(mh, [spr.anchors[n] for n in HAND_ANCHORS])
        got_a = apply_h(ma, [arm.anchors[n] for n in ARM_ANCHORS])
        hand_err.append(np.hypot(*(got_h - true_h).T).max())
        arm_err.append(np.hypot(*(got_a - true_a).T).max())
    assert max(join) < 1.0
    hand_w = rig.sprite("right", "rest").image.shape[1]
    assert max(hand_err) < 0.25 * hand_w  # azimuth steps of 30 degrees, one tilt: approximate
    assert max(arm_err) < 0.15 * hand_w
    assert np.median(arm_err) < 0.08 * hand_w


def test_nearest_azimuth_with_hysteresis_and_crossfade(scene) -> None:
    _, view, _, geo = scene
    rig = _rig(scene)
    td = rig.tilt
    for i in PINS:
        rig.reset()
        pl = _placed(rig, geo.pins_xy[i])
        assert abs(td.offsets(pl)[pl.view[0]]) <= 15.0 + VIEW_HYSTERESIS_DEG
    # a heading just past the boundary between two views does not flip the view back and forth
    rig.reset()
    pl = _placed(rig, geo.pins_xy[40])
    cur = pl.view[0]
    off = td.offsets(pl)
    second = int(np.argsort(np.abs(off))[1])
    td._state["right"] = (second, None, 0.0)  # pretend the other view is current
    shifted = td.choose(pl, 10.0)
    if abs(off[cur]) + VIEW_HYSTERESIS_DEG < abs(off[second]):
        assert shifted[:2] == (cur, second)  # switched, fading the old view out
        mid = td.choose(pl, 10.0 + VIEW_CROSSFADE_S / 2)
        assert mid[2] == pytest.approx(0.5)
        assert td.choose(pl, 10.0 + VIEW_CROSSFADE_S)[1] is None
    else:
        assert shifted[0] == second  # within the hysteresis: stays


def test_with_pose_keeps_the_view(scene) -> None:
    _, _, _, geo = scene
    rig = _rig(scene)
    pl = _placed(rig, geo.pins_xy[10])
    assert rig.with_pose(pl, "rest").view == pl.view


def test_arm_reaches_the_frame_border(scene) -> None:
    """The arm continues past its sprite (BORDER_REPLICATE) out of the frame: no arm end on screen."""
    cfg, view, _, geo = scene
    w, h = cfg.output.width, cfg.output.height
    rig = _rig(scene)
    for i in range(0, 200, 25):
        rig.reset()
        pl = _placed(rig, geo.pins_xy[i])
        frame = np.zeros((h, w, 4), np.uint8)
        frame[..., 3] = 255
        rig.draw(frame, [(pl, 1.0)])
        hit = frame[..., :3].max(axis=2) > 0
        border = np.concatenate([hit[0], hit[-1], hit[:, 0], hit[:, -1]])
        assert border.any(), f"pin {i}: the arm ends inside the frame"


def test_hand_smaller_on_the_far_side(scene) -> None:
    """Perspective: the same hand covers fewer screen pixels at the far (top) side of the board."""
    _, view, _, geo = scene
    rig = _rig(scene)
    pins = np.asarray(geo.pins_xy)
    screen = view.project(pins)
    far, near = int(np.argmin(screen[:, 1])), int(np.argmax(screen[:, 1]))

    def hand_width(i: int) -> float:
        rig.reset()
        pl = _placed(rig, pins[i])
        hands, _ = rig.tilt.matrices(pl, view.H)
        spr = rig.tilt.prepared("right", pl.pose, pl.view[0])
        a = apply_h(hands[0][1], [spr.anchors["thread_exit"], spr.anchors["fingertip"]])
        return float(np.hypot(*(a[1] - a[0])))

    assert hand_width(far) < 0.9 * hand_width(near)
    assert view.project([pins[far]])[0][1] < view.project([pins[near]])[0][1]


def test_draw_hand_layers_tilted(scene) -> None:
    """The video's hand layers on a tilted scene: threads and hand land at the projected fingertip."""
    from stringart.render import draw_hand_layers
    from stringart.render.canvas import ThreadCanvas
    from stringart.render.hand import HandAnimator
    from stringart.render.scene import build_static_layers, pin_radius

    cfg, view, plane, _ = scene
    layers = build_static_layers(plane, 200, PinNumbering(), 600)
    seq = np.array([0, 60, 120, 30])
    r_pin = pin_radius(plane, layers.geometry)
    canvas = ThreadCanvas(layers, seq, 200, PinNumbering(), 0.3, 600, "#1d2433", pin_radius_px=r_pin)
    starts = np.array([0.0, 1.0, 2.0])
    hands = HandAnimator(
        plane.hands,
        layers.geometry,
        (plane.output.width, plane.output.height),
        seq,
        starts,
        starts + 1.0,
        view=view,
    )
    frame = view.warp(layers.compose())
    before = frame.copy()
    draw_hand_layers(frame, canvas, hands, plane, 1.5, None, view)
    st, _ = hands.place(1.5)
    tip = view.project([st.xy])[0]
    x, y = int(round(tip[0])), int(round(tip[1]))
    changed = np.abs(frame.astype(int) - before.astype(int)).max(axis=2) > 8
    assert changed[max(y - 40, 0) : y + 40, max(x - 40, 0) : x + 40].any()
    assert frame.shape == before.shape == (cfg.output.height, cfg.output.width, 4)


def test_view_placement_field_default_none(scene) -> None:
    """Top-down rigs leave `view` unset."""
    _, _, plane, geo = scene
    rig = HandRig(plane.hands, geo, (plane.output.width, plane.output.height))
    pl = _placed(rig, geo.pins_xy[0])
    assert pl.view is None and rig.tilt is None
    assert replace(pl).view is None


@pytest.mark.slow
def test_cli_render_tilted_preview(tmp_path: Path) -> None:
    """The 3/4 preset renders end to end (preview size, intro zoom, support hand, a few lines)."""
    import yaml
    from PIL import Image
    from typer.testing import CliRunner

    from stringart.cli import app
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    data = load_scene_config(PRESET).model_dump(mode="json")
    cx = data["board"]["center"][0]
    sx, sy = data["hands"]["shoulder_anchors"]["right"]
    data["hands"]["support_hand"] = True
    data["hands"]["shoulder_anchors"]["left"] = [2 * cx - sx, sy]
    data["background"]["file"] = None
    data["timing"].update({"intro_s": 1.0, "outro_s": 1.5, "target_duration_s": 5})
    scene = tmp_path / "scene.yaml"
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=12, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq_file = generate_from_image(img, cfg, tmp_path).paths.json
    out = tmp_path / "tilt.mp4"
    args = ["render", str(seq_file), "-s", str(scene), "-o", str(out), "--preview", "-q"]
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 0, r.output
    assert out.stat().st_size > 1000
    thumb = np.asarray(Image.open(out.with_suffix("").with_name("tilt.thumb.png")))
    assert thumb.shape[:2] == (540, 960)
