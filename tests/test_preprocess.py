from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stringart.config import GeneratorConfig
from stringart.generator.darkness import linear_to_srgb, srgb_to_linear
from stringart.generator.preprocess import (
    circle_mask,
    load_image,
    preprocess,
    processed_brightness,
    save_target_png,
    square_crop_box,
    target_preview,
)
from stringart.geometry.pins import pin_positions_for_image

R = 64


def _cfg(**pre: object) -> GeneratorConfig:
    return GeneratorConfig(resolution=R, num_pins=60, min_distance=5, preprocess=pre)


def _gray(value: int, h: int = 80, w: int = 100) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_srgb_linear_known_values_and_roundtrip() -> None:
    assert srgb_to_linear(np.array(0.5)) == pytest.approx(0.21404, abs=1e-4)
    assert srgb_to_linear(np.array([0.0, 1.0])) == pytest.approx([0.0, 1.0])
    v = np.linspace(0, 1, 257, dtype=np.float32)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(v)), v, atol=1e-5)


def test_load_image_exif_orientation(tmp_path: Path) -> None:
    arr = np.zeros((20, 40, 3), dtype=np.uint8)
    arr[:, :20] = 255  # left half white
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    p = tmp_path / "rot.jpg"
    Image.fromarray(arr).save(p, exif=exif, quality=95)
    out = load_image(p)
    assert out.shape == (40, 20, 3)
    assert out[:20].mean() > 200 and out[20:].mean() < 50  # white half now on top


def test_load_image_rgba_on_white_and_missing(tmp_path: Path) -> None:
    p = tmp_path / "a.png"
    Image.fromarray(np.zeros((8, 8, 4), dtype=np.uint8), mode="RGBA").save(p)
    assert (load_image(p) == 255).all()
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "none.png")


def test_square_crop_box() -> None:
    assert square_crop_box(80, 100) == (10, 0, 80)
    assert square_crop_box(120, 90) == (0, 15, 90)
    assert square_crop_box(80, 100, (5, 6, 50)) == (5, 6, 50)
    with pytest.raises(ValueError, match="outside"):
        square_crop_box(80, 100, (60, 0, 50))


def test_uniform_gray_without_clahe_is_exact_linear() -> None:
    t = preprocess(_gray(128), _cfg(clahe=False))
    assert t.darkness.shape == (R, R) and t.darkness.dtype == np.float32
    expected = 1.0 - srgb_to_linear(np.array(128 / 255))
    np.testing.assert_allclose(t.darkness[t.mask], expected, atol=1e-5)
    assert t.crop == (10, 0, 80)


def test_mask_matches_pin_circle() -> None:
    t = preprocess(_gray(0), _cfg(clahe=False))
    assert (t.darkness[~t.mask] == 0).all() and (t.importance[~t.mask] == 0).all()
    assert (t.importance[t.mask] == 1).all()
    np.testing.assert_array_equal(t.mask, circle_mask(R))
    # every pin is within ~1px of the mask edge
    xy = pin_positions_for_image(60, R)
    for x, y in xy:
        assert (
            t.mask[int(round(y)), int(round(x))]
            or t.mask[int(round(y + np.sign(R / 2 - y))), int(round(x + np.sign(R / 2 - x)))]
        )
    assert not t.mask[0, 0] and t.mask[R // 2, R // 2]


def test_darker_input_gives_more_darkness_and_invert_flips() -> None:
    ramp = np.tile(np.linspace(0, 255, 100).astype(np.uint8)[None, :, None], (100, 1, 3))
    t = preprocess(ramp, _cfg(clahe=False))
    row = t.darkness[R // 2, 2:-2]
    assert (np.diff(row) <= 1e-6).all() and row[0] > 0.95 and row[-1] < 0.15
    inv = preprocess(ramp, _cfg(clahe=False, invert=True))
    np.testing.assert_allclose(inv.darkness[t.mask], 1.0 - t.darkness[t.mask], atol=1e-6)


def test_gamma_above_one_darkens() -> None:
    base = preprocess(_gray(160), _cfg(clahe=False)).darkness
    dark = preprocess(_gray(160), _cfg(clahe=False, gamma=1.5)).darkness
    assert dark[R // 2, R // 2] > base[R // 2, R // 2]


def test_clahe_increases_local_contrast_and_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    low = (110 + rng.integers(0, 20, size=(R, R))).astype(np.uint8)
    rgb = np.repeat(low[..., None], 3, axis=2)
    plain = processed_brightness(rgb, _cfg(clahe=False))
    eq = processed_brightness(rgb, _cfg(clahe=True))
    assert eq.std() > 2 * plain.std()
    a = preprocess(rgb, _cfg()).darkness
    b = preprocess(rgb, _cfg()).darkness
    np.testing.assert_array_equal(a, b)


def test_preview_roundtrip_and_save(tmp_path: Path) -> None:
    rgb = _gray(90, R, R)
    cfg = _cfg(clahe=False)
    t = preprocess(rgb, cfg)
    prev = target_preview(t)
    assert prev.dtype == np.uint8
    assert abs(int(prev[R // 2, R // 2]) - 90) <= 1  # preview shows the (processed) sRGB brightness
    assert prev[0, 0] == 255
    out = save_target_png(t, tmp_path / "sub" / "target.png")
    assert Image.open(out).size == (R, R)


def test_path_input_and_errors(tmp_path: Path) -> None:
    p = tmp_path / "g.png"
    Image.fromarray(_gray(200)).save(p)
    assert preprocess(p, _cfg()).darkness.shape == (R, R)
    with pytest.raises(ValueError, match="remove_background"):
        preprocess(p, _cfg(remove_background=True))
    with pytest.raises(ValueError, match="uint8 RGB"):
        preprocess(np.zeros((10, 10), dtype=np.uint8), _cfg())


ASTRONAUT = Path(__file__).resolve().parent / "data" / "astronaut.png"


def test_detect_faces_on_astronaut() -> None:
    from stringart.generator.preprocess import crop_and_resize, detect_faces, luma

    rgb = load_image(ASTRONAUT)
    sq = crop_and_resize(rgb, (110, 0, 300), 128)
    faces = detect_faces(luma(sq))
    assert len(faces) == 1
    x, y, w, h = faces[0]
    cx, cy = x + w / 2, y + h / 2
    assert 40 < cx < 90 and 30 < cy < 80 and 25 < w < 70  # face in the upper middle of the crop
    assert detect_faces(luma(sq)) == faces  # deterministic


def test_face_weight_map_shape_and_peak() -> None:
    from stringart.generator.preprocess import face_weight_map

    g = face_weight_map(R, ((10, 10, 21, 21), (40, 30, 11, 11)))
    assert g.shape == (R, R) and g.dtype == np.float32
    assert g[20, 20] == pytest.approx(1.0) and g[35, 45] == pytest.approx(1.0)
    assert g.max() <= 1.0 and g[0, R - 1] < 0.01
    np.testing.assert_allclose(g[20, 10:20], g[20, 30:20:-1], atol=1e-6)  # symmetric around face center
    assert face_weight_map(R, ()).max() == 0


def test_face_importance_raises_weight_on_face() -> None:
    rgb = load_image(ASTRONAUT)
    cfg = GeneratorConfig(
        resolution=128,
        num_pins=60,
        min_distance=5,
        preprocess={"importance_strength": 2.0, "tone_weight": 0.0, "background_weight": 1.0},
    )
    t = preprocess(rgb, cfg, crop=(110, 0, 300))
    assert len(t.faces) == 1
    x, y, w, h = t.faces[0]
    assert t.importance[y + h // 2, x + w // 2] == pytest.approx(3.0, abs=0.05)
    assert (t.importance[~t.mask] == 0).all() and t.importance[t.mask].min() >= 1.0
    off = preprocess(
        rgb,
        cfg.model_copy(update={"preprocess": cfg.preprocess.model_copy(update={"face_importance": False})}),
        crop=(110, 0, 300),
    )
    assert off.faces == () and (off.importance[off.mask] == 1).all()


def test_no_face_means_uniform_importance() -> None:
    t = preprocess(_gray(120), _cfg(face_importance=True))
    assert t.faces == () and (t.importance[t.mask] == 1).all()


def test_auto_face_crop_frames_the_face() -> None:
    from stringart.generator.preprocess import face_crop_box

    rgb = load_image(ASTRONAUT)
    x, y, side = face_crop_box(rgb, 2.6)
    assert 0 <= x and 0 <= y and x + side <= 512 and y + side <= 512
    assert 200 <= side <= 320  # head and shoulders, not the whole frame
    # the face (upper middle of the 512px image) lies inside the crop
    assert x < 220 and x + side > 330 and y < 60


def test_auto_crop_fallbacks_and_overrides() -> None:
    from stringart.generator.preprocess import face_crop_box

    tall = _gray(140, h=200, w=100)
    wide = _gray(140, h=100, w=200)
    assert face_crop_box(tall, 2.6) == (0, 25, 100)  # no face: tall image biased upward
    assert face_crop_box(wide, 2.6) == (50, 0, 100)  # no face: centered
    rgb = load_image(ASTRONAUT)
    cfg = GeneratorConfig(resolution=64, num_pins=40, min_distance=5)
    assert preprocess(rgb, cfg).crop != (0, 0, 512)  # face mode by default
    centered = cfg.model_copy(
        update={"preprocess": cfg.preprocess.model_copy(update={"auto_crop": "center"})}
    )
    assert preprocess(rgb, centered).crop == (0, 0, 512)
    assert preprocess(rgb, cfg, crop=(10, 20, 100)).crop == (10, 20, 100)  # explicit crop wins


def test_face_nms_and_small_face_filter() -> None:
    from stringart.generator.preprocess import _iou

    assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert _iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert _iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
