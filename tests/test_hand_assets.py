import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from stringart.config import ConfigError, HandsConfig, HandStyleConfig, SceneConfig, load_scene_config
from stringart.render import scale_scene
from stringart.render.hand import (
    REQUIRED_POSES,
    HandAssetError,
    HandSpriteSet,
    load_hand_set,
    style_pose,
    to_premultiplied,
)

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"


@pytest.fixture(scope="module")
def hands() -> HandSpriteSet:
    return load_hand_set(SET_DIR)


def _premul_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(to_premultiplied(img) * 255), 0, 255).astype(np.uint8)


def _nail_mask(pose) -> np.ndarray:
    m = np.zeros(pose.image.shape[:2], bool)
    ox, oy = pose.nails_offset
    h, w = pose.nails.shape[:2]
    m[oy : oy + h, ox : ox + w] = pose.nails[..., 3] > 0
    return m


def test_set_has_all_poses_and_consistent_anchors(hands: HandSpriteSet) -> None:
    assert set(REQUIRED_POSES) <= set(hands.poses)
    assert {"silver_chain", "gold_bangle", "pearl_beads", "red_string", "ring"} <= set(hands.accessories)
    assert hands.license == "CC0-1.0"
    for name, p in hands.poses.items():
        img = p.image
        h, w = img.shape[:2]
        # fingertip and thread exit lie on (or right next to) the hand
        for key in ("fingertip", "thread_exit", "wrist"):
            x, y = (int(round(v)) for v in getattr(p, key))
            near = img[max(y - 12, 0) : y + 13, max(x - 12, 0) : x + 13, 3]
            assert near.max() > 200, (name, key)
        if hands.layered:  # hand layer: fades out along the forearm, over the arm layers (task 5.9)
            assert img[-1, :, 3].max() == 0 and p.elbow is not None
            assert p.arm_exit[1] < p.elbow[1] and p.arm_exit_width > 0.3 * p.hand_width_px
        else:  # the arm leaves through the bottom edge, around arm_exit
            cols = np.nonzero(img[-1, :, 3] > 128)[0]
            assert abs(cols.mean() - p.arm_exit[0]) < 1.0 and p.arm_exit[1] == h - 1
            assert p.arm_exit_width == len(cols)
        # arm direction points from the fingertip to the arm exit (downwards in the sprite)
        d = math.degrees(math.atan2(p.arm_exit[1] - p.fingertip[1], p.arm_exit[0] - p.fingertip[0]))
        assert d == pytest.approx(p.arm_direction_deg, abs=0.01) and 45 < d < 135
        # transparent background, clean edges: corners empty, no stray opaque pixels at the top
        assert img[0, 0, 3] == 0 and img[0, -1, 3] == 0
        arm_len = math.dist(p.fingertip, p.elbow) if p.elbow is not None else h
        assert 0.3 * arm_len < p.hand_width_px * 6 < 1.6 * arm_len, name  # hand vs arm proportions
        # nails exist and sit inside the hand
        assert p.nails is not None
        assert (img[..., 3][_nail_mask(p)] > 0).all()
        for acc, (arr, (ox, oy)) in p.accessories.items():
            assert ox >= 0 and oy >= 0 and ox + arr.shape[1] <= w and oy + arr.shape[0] <= h, (name, acc)


def test_natural_style_is_the_plain_sprite(hands: HandSpriteSet) -> None:
    pose = hands.poses["pinch"]
    out = style_pose(pose, HandStyleConfig())
    assert out.dtype == np.uint8 and out.shape == pose.image.shape
    assert np.array_equal(out, _premul_u8(pose.image))


@pytest.mark.parametrize("nails", ["nude_pink", "classic_red", "french", "glitter", "pastel"])
def test_nail_presets_change_only_nails(hands: HandSpriteSet, nails: str) -> None:
    pose = hands.poses["rest"]
    plain = _premul_u8(pose.image).astype(int)
    out = style_pose(pose, HandStyleConfig(nails=nails)).astype(int)
    changed = np.abs(out - plain).max(axis=2) > 0
    mask = _nail_mask(pose)
    assert changed.any() and not (changed & ~mask).any()
    assert np.array_equal(out[..., 3], plain[..., 3])  # silhouette unchanged
    if nails == "classic_red":
        px = out[mask & (pose.nails_full_alpha if hasattr(pose, "nails_full_alpha") else mask)]
        assert px[:, 0].mean() > 1.8 * px[:, 1].mean()


def test_french_tips_are_lighter_and_pastel_varies_per_finger(hands: HandSpriteSet) -> None:
    pose = hands.poses["rest"]
    ox, oy = pose.nails_offset
    n = pose.nails
    h, w = n.shape[:2]
    out = style_pose(pose, HandStyleConfig(nails="french"))[oy : oy + h, ox : ox + w].astype(float)
    full = n[..., 3] > 250
    tip, body = full & (n[..., 1] > 200), full & (n[..., 1] < 20)
    assert tip.sum() > 20 and body.sum() > 20
    assert out[..., :3][tip].mean() > out[..., :3][body].mean() + 15
    past = style_pose(pose, HandStyleConfig(nails="pastel"))[oy : oy + h, ox : ox + w].astype(float)
    fids = np.rint(n[..., 2] / 51)
    present = [f for f in range(1, 6) if (full & (fids == f)).sum() > 10]
    assert len(present) >= 4
    means = np.array([past[..., :3][full & (fids == f)].mean(axis=0) for f in present])
    assert np.ptp(means, axis=0).max() > 15  # different colours on different fingers


def test_custom_nail_color_and_validation() -> None:
    with pytest.raises(ValueError, match="nail_color"):
        HandStyleConfig(nails="custom")
    HandStyleConfig(nails="custom", nail_color="#123456")
    with pytest.raises(ValueError):
        HandStyleConfig(bracelet="diamond")


def test_bracelet_and_ring_only_add_coverage(hands: HandSpriteSet) -> None:
    pose = hands.poses["pinch"]
    plain = _premul_u8(pose.image)
    for bracelet in ("silver_chain", "gold_bangle", "pearl_beads", "red_string"):
        out = style_pose(pose, HandStyleConfig(bracelet=bracelet, ring=True))
        assert (out[..., 3].astype(int) >= plain[..., 3].astype(int) - 1).all()
        changed = np.abs(out.astype(int) - plain.astype(int)).max(axis=2) > 2
        boxes = np.zeros(changed.shape, bool)
        for acc in (bracelet, "ring"):
            arr, (ox, oy) = pose.accessories[acc]
            boxes[oy : oy + arr.shape[0], ox : ox + arr.shape[1]] = True
        assert changed.sum() > 100 and not (changed & ~boxes).any(), bracelet
        # the bracelet sits on the forearm, between the wrist and the arm exit
        arr, (ox, oy) = pose.accessories[bracelet]
        cy = oy + arr.shape[0] / 2
        assert pose.wrist[1] - 40 < cy < pose.arm_exit[1], bracelet


def test_left_hand_is_a_mirror(hands: HandSpriteSet) -> None:
    left = hands.left()
    r, lp = hands.poses["pinch"], left.poses["pinch"]
    w = r.image.shape[1]
    assert np.array_equal(lp.image, r.image[:, ::-1])
    assert lp.fingertip == pytest.approx((w - 1 - r.fingertip[0], r.fingertip[1]))
    assert lp.arm_direction_deg == pytest.approx(180 - r.arm_direction_deg)
    style = HandStyleConfig(nails="classic_red", bracelet="gold_bangle", ring=True)
    assert np.array_equal(left.styled(style)["pinch"], hands.styled(style)["pinch"][:, ::-1])


def test_broken_sets_are_reported(tmp_path: Path) -> None:
    with pytest.raises(HandAssetError, match="not found"):
        HandSpriteSet.load(tmp_path)
    bad = tmp_path / "bad"
    shutil.copytree(SET_DIR, bad)
    meta = json.loads((bad / "hands.json").read_text())
    del meta["poses"]["tug"]
    (bad / "hands.json").write_text(json.dumps(meta))
    with pytest.raises(HandAssetError, match="missing poses"):
        HandSpriteSet.load(bad)
    meta = json.loads((SET_DIR / "hands.json").read_text())
    meta["poses"]["tug"]["fingertip"] = [-5, 10]
    (bad / "hands.json").write_text(json.dumps(meta))
    with pytest.raises(HandAssetError, match="fingertip"):
        HandSpriteSet.load(bad)


def test_hands_config() -> None:
    h = HandsConfig()
    assert h.model == "young_female" and h.handedness == "right" and h.style.nails == "natural"
    assert h.phases.tug + h.phases.carry + h.phases.wrap == pytest.approx(1.0)
    with pytest.raises(ValueError, match="must be 1"):
        HandsConfig.model_validate({"phases": {"tug": 0.5, "carry": 0.6, "wrap": 0.2}})
    with pytest.raises(ValueError):
        SceneConfig.model_validate({"sheet": {"enabled": True}})  # instruction sheet was dropped
    with pytest.raises(ValueError):
        HandsConfig.model_validate({"second_hand_on_sheet": True})


def test_presets_use_the_craftsman_hand(tmp_path: Path) -> None:
    for name in ("topdown_wood_vertical", "topdown_wood_landscape", "horizontal_wood"):
        cfg = load_scene_config(ROOT / "configs" / "scene" / f"{name}.yaml")
        assert cfg.hands.enabled and cfg.hands.model == "young_female"
        hand_set = load_hand_set(ROOT / cfg.hands.sprites_dir / cfg.hands.model)
        hand_set.styled(cfg.hands.style)  # every preset style exists in the set
    bad = tmp_path / "s.yaml"
    bad.write_text("sheet: { enabled: true }\n")
    with pytest.raises(ConfigError):
        load_scene_config(bad)


def test_scale_scene_scales_hand_pixels() -> None:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    half = scale_scene(cfg, 0.5)
    assert half.hands.shoulder_anchors["right"] == (695.0, 625.0)
    assert half.hands.spool_anchor == (590.0, 1050.0)
    assert half.hands.wrap_radius_px == cfg.hands.wrap_radius_px / 2
    assert half.hands.shadow.blur_px == cfg.hands.shadow.blur_px / 2
    assert half.hands.scale == cfg.hands.scale  # relative to the board
