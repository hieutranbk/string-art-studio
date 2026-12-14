"""Runtime relighting of the hand sprites for the scene light (task 5.8, docs/09 §B.2)."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from stringart.config import HandStyleConfig, PinNumbering, SceneConfig, load_scene_config
from stringart.generator.darkness import srgb_to_linear
from stringart.render.hand import (
    HandPlacement,
    HandRig,
    HandSpriteSet,
    load_hand_set,
    placement_matrix,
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


def _rig(scene: SceneConfig, sprites: HandSpriteSet | None = None, **hands: object) -> HandRig:
    cfg = scene.hands.model_copy(update=hands)
    geo = scene_geometry(scene, 200, PinNumbering())
    return HandRig(
        cfg, geo, (scene.output.width, scene.output.height), sprites=sprites or load_hand_set(SET_DIR)
    )


def _turned(rig: HandRig, angle_deg: float, side: str = "right", pose: str = "pinch") -> HandPlacement:
    """A placement of `pose` whose sprite is turned by `angle_deg` (image coordinates)."""
    p = rig.place((540.0, 900.0), 0.0, pose=pose, side=side)
    spr = rig.sprite(side, pose)
    m = placement_matrix(spr.arm_exit, p.anchor, angle_deg, p.scale)
    return replace(p, angle_deg=angle_deg, matrix=m)


def _azimuth(v: tuple[float, float]) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def _diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _back_of_hand(rig: HandRig, side: str = "right", pose: str = "pinch") -> np.ndarray:
    """Opaque, camera-facing pixels between the knuckles and the wrist (flat indices)."""
    spr = rig.sprite(side, pose)
    rl = spr.relight
    assert rl is not None
    h, w = rl.shape
    ys = rl.idx // w
    y_lo = spr.fingertip[1] + 0.35 * (spr.wrist[1] - spr.fingertip[1])
    sel = (rl.alpha == 255) & (rl.normal[:, 2] > 0.5) & (ys > y_lo) & (ys < spr.wrist[1])
    assert sel.sum() > 300
    return sel


def _light_azimuth_in_frame(rig: HandRig, img: np.ndarray, pl: HandPlacement, sel: np.ndarray) -> float:
    """Direction of the brightness gradient over the back of the hand, in frame coordinates: least
    squares lum = c0 + c1 nx + c2 ny + c3 nz + c4 nz^2 on the frame-space normals; (c1, c2) points
    towards the light."""
    rl = rig.sprite(pl.side, pl.pose).relight
    assert rl is not None
    flat = img.reshape(-1, 4)[rl.idx[sel]]
    lum = srgb_to_linear(flat[:, :3].astype(np.float64) / 255.0) @ np.array([0.2126, 0.7152, 0.0722])
    phi = math.atan2(pl.matrix[1, 0], pl.matrix[0, 0])
    n = rl.normal[sel].astype(np.float64)
    nx = math.cos(phi) * n[:, 0] - math.sin(phi) * n[:, 1]
    ny = math.sin(phi) * n[:, 0] + math.cos(phi) * n[:, 1]
    nz = n[:, 2]  # the hand surface tilts one way: keep the nz-only (ambient) part out of (c1, c2)
    x = np.stack([np.ones_like(nx), nx, ny, nz, nz * nz], axis=1)
    c = np.linalg.lstsq(x, lum, rcond=None)[0]
    return _azimuth((c[1], c[2]))


def test_scene_light_is_opposite_the_shadow(scene: SceneConfig) -> None:
    rig = _rig(scene)
    assert rig.light_world is not None
    ox, oy = scene.hands.shadow.offset
    assert _diff_deg(_azimuth(rig.light_world[:2]), _azimuth((-ox, -oy))) < 1e-6
    assert rig.light_world[2] > 0
    # same elevation as the light the sprites were rendered with
    l0 = rig.sprites.shading.light_dir
    assert math.hypot(*rig.light_world[:2]) == pytest.approx(math.hypot(l0[0], l0[1]))


def test_light_direction_on_the_hand_holds_while_it_turns(scene: SceneConfig) -> None:
    """Acceptance 5.8: the light gradient on the back of the hand stays within +-10 deg of the scene
    light while the hand turns -90 .. +90 deg; the baked sprite turns its light with the hand."""
    rig = _rig(scene)
    assert rig.light_world is not None
    target = _azimuth(rig.light_world[:2])
    sel = _back_of_hand(rig)
    base = rig.place((540.0, 900.0), 0.0).angle_deg
    baked_err = []
    for turn in range(-90, 91, 15):
        pl = _turned(rig, base + turn)
        lit = rig.sprite_image(pl)
        assert _diff_deg(_light_azimuth_in_frame(rig, lit, pl, sel), target) <= 10.0, turn
        baked = rig.sprite(pl.side, pl.pose).image
        baked_err.append(_diff_deg(_light_azimuth_in_frame(rig, baked, pl, sel), target))
    assert max(baked_err) > 45.0  # without relighting the highlight would follow the hand


def test_original_light_returns_the_styled_sprite(scene: SceneConfig) -> None:
    style = HandStyleConfig(nails="classic_red", bracelet="gold_bangle", ring=True)
    for side in ("right", "left"):
        anchors = scene.hands.shoulder_anchors | {"left": (-260.0, 1900.0)}
        rig = _rig(scene, style=style, handedness=side, shoulder_anchors=anchors)
        hs = rig.sprites.left() if side == "left" else rig.sprites
        assert rig.light_world is not None and hs.shading is not None
        # turn the sprite so that the scene light lands on the light it was rendered with
        turn = _azimuth(rig.light_world[:2]) - _azimuth(hs.shading.light_dir[:2])
        pl = _turned(rig, turn, side=side)
        lit = rig.sprite_image(pl).astype(np.int16)
        ref = rig.sprite(side, "pinch").image.astype(np.int16)
        assert np.array_equal(lit[..., 3], ref[..., 3])
        on = ref[..., 3] == 255
        assert np.abs(lit[..., :3] - ref[..., :3])[on].mean() < 1.0, side


def test_nails_and_accessories_are_relit(scene: SceneConfig) -> None:
    style = HandStyleConfig(nails="classic_red", bracelet="gold_bangle", ring=True)
    rig = _rig(scene, style=style)
    pose = rig.sprites.poses["pinch"]
    spr = rig.sprite("right", "pinch")
    k = spr.image.shape[1] / pose.image.shape[1]

    def mask(layer: np.ndarray, off: tuple[int, int]) -> np.ndarray:
        m = np.zeros(pose.image.shape[:2], np.uint8)
        h, w = layer.shape[:2]
        m[off[1] : off[1] + h, off[0] : off[0] + w] = layer[..., 3] >= 250
        import cv2

        small = cv2.resize(m, (spr.image.shape[1], spr.image.shape[0]), interpolation=cv2.INTER_AREA)
        return cv2.erode(small, np.ones((2, 2), np.uint8)) > 0 if k < 1 else small > 0

    nails = mask(pose.nails, pose.nails_offset) & (spr.image[..., 3] == 255)
    bangle = mask(*pose.accessories["gold_bangle"]) & (spr.image[..., 3] == 255)
    assert nails.sum() > 20 and bangle.sum() > 50
    base = rig.place((540.0, 900.0), 0.0).angle_deg
    a = rig.sprite_image(_turned(rig, base)).astype(np.float32)
    b = rig.sprite_image(_turned(rig, base + 180.0)).astype(np.float32)
    for img in (a, b):  # the polish stays red under any light
        rgb = img[nails][:, :3].mean(0)
        assert rgb[0] > rgb[1] + 40 and rgb[0] > rgb[2] + 40
    assert np.abs(a - b)[nails][:, :3].mean() > 3.0
    assert np.abs(a - b)[bangle][:, :3].mean() > 3.0


def test_relight_off_or_v1_set_keeps_the_baked_sprite(scene: SceneConfig) -> None:
    off = _rig(scene, relight=False)
    assert off.light_world is None
    pl = _turned(off, 30.0)
    assert off.sprite("right", "pinch").relight is None
    assert off.sprite_image(pl) is off.sprite("right", "pinch").image
    full = load_hand_set(SET_DIR)
    v1 = HandSpriteSet(full.name, full.poses, full.accessories, full.license)  # no shading
    rig = _rig(scene, sprites=v1)
    assert (
        rig.light_world is None and rig.sprite_image(_turned(rig, 30.0)) is rig.sprite("right", "pinch").image
    )


def test_no_shadow_direction_means_no_relight(scene: SceneConfig) -> None:
    rig = _rig(scene, shadow=scene.hands.shadow.model_copy(update={"offset": (0.0, 0.0)}))
    assert rig.light_world is None


def test_relit_sprites_are_cached_per_degree(scene: SceneConfig) -> None:
    rig = _rig(scene)
    a = rig.sprite_image(_turned(rig, 10.0))
    assert rig.sprite_image(_turned(rig, 10.2)) is a
    assert rig.sprite_image(_turned(rig, 14.0)) is not a


def test_draw_uses_the_relit_sprite(scene: SceneConfig) -> None:
    on, off = _rig(scene), _rig(scene, relight=False)
    w, h = scene.output.width, scene.output.height
    frames = []
    for rig in (on, off):
        frame = np.full((h, w, 4), 200, np.uint8)
        rig.draw(frame, [(_turned(rig, 120.0), 1.0)])
        frames.append(frame.astype(np.int16))
    changed = np.abs(frames[0] - frames[1])[..., :3].max(-1) > 4
    assert changed.sum() > 1000
