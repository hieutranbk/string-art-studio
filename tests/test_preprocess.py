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
