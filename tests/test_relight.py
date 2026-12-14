"""Relightable hand sprites (task 5.7, docs/09 §B.2)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from stringart.render.hand import HandAssetError, HandSpriteSet, load_hand_set
from stringart.render.relight import (
    DIFFUSE_TERMS,
    SPECULAR_TERMS,
    RelightMaps,
    ShadingModel,
    decode_normals,
    encode_normals,
    fit_shading,
    shade,
    shade_linear,
    shading_from_json,
    unit,
)

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"


@pytest.fixture(scope="module")
def hands() -> HandSpriteSet:
    return load_hand_set(SET_DIR)


def _random_normals(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.abs(v[:, 2]) + 0.3  # facing the camera
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def _mean_error(relit: np.ndarray, beauty: np.ndarray) -> float:
    sel = beauty[..., 3] >= 250
    return float(np.abs(relit[..., :3].astype(np.float32) - beauty[..., :3])[sel].mean())


def test_normal_encoding_round_trip() -> None:
    n = _random_normals(np.random.default_rng(0), 1000).reshape(10, 100, 3)
    back = decode_normals(encode_normals(n))
    cos = np.clip((back * n).sum(-1), -1, 1)
    assert np.degrees(np.arccos(cos)).max() < 1.0
    assert np.allclose(np.linalg.norm(back, axis=-1), 1.0, atol=1e-5)


def test_mirrored_maps_flip_normal_x() -> None:
    rng = np.random.default_rng(1)
    n = _random_normals(rng, 12).reshape(3, 4, 3)
    normal = np.dstack([encode_normals(n), np.arange(12, dtype=np.uint8).reshape(3, 4)])
    flat = np.full((3, 4, 4), 200, np.uint8)
    maps = RelightMaps(flat.copy(), normal, flat.copy(), height_scale=0.5)
    m = maps.mirrored()
    dn, dm = maps.normals(), m.normals()
    assert np.allclose(dm[:, ::-1, 0], -dn[..., 0], atol=0.01)
    assert np.allclose(dm[:, ::-1, 1:], dn[..., 1:], atol=0.01)
    assert np.array_equal(m.height_px()[:, ::-1], maps.height_px())
    assert m.height_scale == 0.5


def test_fit_recovers_synthetic_coefficients() -> None:
    rng = np.random.default_rng(2)
    k = 20_000
    n = _random_normals(rng, k)
    ao = rng.uniform(0.3, 1.0, k).astype(np.float32)
    albedo = rng.uniform(0.1, 0.8, (k, 3)).astype(np.float32)
    spec = rng.uniform(0.02, 0.2, (k, 3)).astype(np.float32)
    light = unit((-0.4, -0.5, 1.0))
    true = ShadingModel(
        16.0,
        np.tile([0.3, -0.2, 0.05, 0.9, 0.05], (3, 1)),
        np.tile([0.6, -1.0, 0.8, 0.2, 1.5, 0.4, 0.3], (3, 1)),
    )
    target = shade_linear(albedo, spec, n, ao, true, light)
    fit = fit_shading(albedo, spec, n, ao, target, light)
    assert fit.shininess == 16.0
    assert fit.fit_error < 0.05
    assert np.allclose(fit.diffuse, true.diffuse, atol=1e-3)
    assert np.allclose(fit.specular, true.specular, atol=1e-2)
    again = shading_from_json(json.loads(json.dumps(fit.to_json())))
    assert again.shininess == fit.shininess and np.allclose(again.diffuse, fit.diffuse, atol=1e-5)


def test_sprite_set_is_relightable(hands: HandSpriteSet) -> None:
    assert hands.relightable and hands.shading is not None
    lx, ly, lz = hands.shading.light_dir
    assert lx < 0 and ly < 0 and lz > 0  # light from the upper left, as the scene shadows
    assert hands.shading.hand.diffuse.shape == (3, len(DIFFUSE_TERMS))
    assert hands.shading.hand.specular.shape == (3, len(SPECULAR_TERMS))
    for name, pose in hands.poses.items():
        assert pose.relight is not None, name
        w, h = pose.size
        for arr in (pose.relight.albedo, pose.relight.normal, pose.relight.surface):
            assert arr.shape == (h, w, 4) and arr.dtype == np.uint8
        # coverage of the albedo map is the sprite's own alpha
        assert np.array_equal(pose.relight.albedo[..., 3], pose.image[..., 3])
        on = pose.image[..., 3] > 128
        n = pose.relight.normals()[on]
        assert np.median(n[:, 2]) > 0.6  # back of the hand faces the camera
        assert pose.relight.height_px()[on].max() > 20  # fingers and wrist stand above the arm
        assert set(pose.accessory_relight) == set(pose.accessories)
        for acc, maps in pose.accessory_relight.items():
            assert maps.albedo.shape[:2] == pose.accessories[acc][0].shape[:2]
            assert acc in hands.shading.accessories


def test_relit_hand_matches_beauty(hands: HandSpriteSet) -> None:
    """Acceptance 5.7: albedo x shading with the original light matches the beauty (< 3/255)."""
    assert hands.shading is not None
    for name, pose in hands.poses.items():
        assert pose.relight is not None
        relit = shade(pose.relight, hands.shading.hand, hands.shading.light_dir)
        assert np.array_equal(relit[..., 3], pose.image[..., 3])
        assert _mean_error(relit, pose.image) < 3.0, name


def test_left_hand_relights_with_mirrored_light(hands: HandSpriteSet) -> None:
    left = hands.left()
    assert left.shading is not None and hands.shading is not None
    assert left.shading.light_dir[0] == -hands.shading.light_dir[0]
    pose = left.poses["pinch"]
    assert pose.relight is not None
    relit = shade(pose.relight, left.shading.hand, left.shading.light_dir)
    assert _mean_error(relit, pose.image) < 3.0
    # with the unmirrored light the left hand would be lit from the wrong side
    wrong = shade(pose.relight, left.shading.hand, hands.shading.light_dir)
    assert _mean_error(wrong, pose.image) > _mean_error(relit, pose.image) + 1.0


def test_relit_light_direction_moves_highlights(hands: HandSpriteSet) -> None:
    assert hands.shading is not None
    pose = hands.poses["pinch"]
    assert pose.relight is not None
    lx, ly, lz = hands.shading.light_dir
    a = shade(pose.relight, hands.shading.hand, (lx, ly, lz)).astype(np.float32)
    b = shade(pose.relight, hands.shading.hand, (-lx, -ly, lz)).astype(np.float32)
    n = pose.relight.normals()
    on = pose.image[..., 3] >= 250
    toward = on & (n[..., 0] * lx + n[..., 1] * ly > 0.25)
    away = on & (n[..., 0] * lx + n[..., 1] * ly < -0.25)
    assert toward.sum() > 500 and away.sum() > 500
    lum_a, lum_b = a[..., :3].mean(-1), b[..., :3].mean(-1)
    # surfaces facing the original light get darker when the light swaps sides, and vice versa
    assert lum_a[toward].mean() > lum_b[toward].mean() + 5
    assert lum_b[away].mean() > lum_a[away].mean() + 5


def _copy_set(tmp_path: Path) -> tuple[Path, dict]:
    dst = tmp_path / "young_female"
    shutil.copytree(SET_DIR, dst)
    return dst, json.loads((dst / "hands.json").read_text(encoding="utf-8"))


def test_v1_set_still_loads(tmp_path: Path) -> None:
    dst, meta = _copy_set(tmp_path)
    for key in ("version", "relightable", "shading"):
        meta.pop(key)
    for pose in meta["poses"].values():
        pose.pop("relight")
        pose.pop("height_range_px")
        for layer in pose["accessories"].values():
            layer.pop("relight")
    for p in dst.glob("*.*.png"):
        if p.name.split(".")[-2] in ("albedo", "normal", "surface"):
            p.unlink()
    (dst / "hands.json").write_text(json.dumps(meta), encoding="utf-8")
    hs = HandSpriteSet.load(dst)
    assert not hs.relightable and hs.shading is None
    assert all(p.relight is None and not p.accessory_relight for p in hs.poses.values())
    assert not hs.left().relightable


def test_relightable_set_needs_shading(tmp_path: Path) -> None:
    dst, meta = _copy_set(tmp_path)
    meta.pop("shading")
    (dst / "hands.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(HandAssetError, match="shading"):
        HandSpriteSet.load(dst)


def test_relight_map_size_is_checked(tmp_path: Path) -> None:
    from PIL import Image

    dst, meta = _copy_set(tmp_path)
    name = meta["poses"]["tug"]["relight"]["normal"]
    Image.new("RGBA", (10, 10)).save(dst / name)
    with pytest.raises(HandAssetError, match="normal map"):
        HandSpriteSet.load(dst)


def test_shading_coefficient_shape_is_checked(tmp_path: Path) -> None:
    dst, meta = _copy_set(tmp_path)
    meta["shading"]["hand"]["diffuse"] = [[1.0, 2.0]] * 3
    (dst / "hands.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(HandAssetError, match="coefficients"):
        HandSpriteSet.load(dst)
