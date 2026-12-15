"""Light-background down-weighting, tone weight and face confidence ranking (docs/03 §2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stringart.config import GeneratorConfig
from stringart.generator.preprocess import (
    background_mask,
    background_weight_map,
    circle_mask,
    face_crop_box,
    load_image,
    preprocess,
    tone_weight_map,
)

R = 128
DATA = Path(__file__).resolve().parent / "data"


def _portrait(bg: int, subject: int = 70) -> np.ndarray:
    """Flat background with a 'head and shoulders' blob touching the bottom edge."""
    img = np.full((R, R), bg, dtype=np.uint8)
    yy, xx = np.mgrid[0:R, 0:R]
    img[(xx - 64) ** 2 + (yy - 50) ** 2 <= 26**2] = subject
    img[(yy > 80) & (np.abs(xx - 64) < 40 + (yy - 80))] = subject
    return np.repeat(img[..., None], 3, axis=2)


def _cfg(**pre: object) -> GeneratorConfig:
    return GeneratorConfig(resolution=R, num_pins=60, min_distance=5, preprocess=pre)


def test_background_mask_finds_rim_connected_background() -> None:
    mask = circle_mask(R)
    gray = _portrait(250)[..., 0].astype(np.float32) / 255.0
    bg, level = background_mask(gray, mask)
    assert level == pytest.approx(250 / 255, abs=0.01)
    assert bg[5, 64] or bg[64, 4]  # near the rim, beside the head
    assert not bg[50, 64] and not bg[110, 64]  # head and shoulders
    assert not (bg & ~mask).any()


def test_background_mask_ignores_flat_and_tiny() -> None:
    mask = circle_mask(R)
    flat = np.full((R, R), 0.9, dtype=np.float32)
    assert not background_mask(flat, mask)[0].any()  # everything "background": no subject, ignored
    noise = np.random.default_rng(0).random((R, R)).astype(np.float32)
    assert not background_mask(noise, mask)[0].any()


def test_background_weight_map_light_only_with_protected_outline() -> None:
    mask = circle_mask(R)
    bg = np.zeros((R, R), dtype=bool)
    bg[:, :40] = True
    f = background_weight_map(bg, 0.98, 0.1)
    assert f.dtype == np.float32 and f.shape == (R, R)
    assert f[64, 10] == pytest.approx(0.1, abs=1e-3)  # deep inside
    assert f[64, 39] > 0.9  # outline band keeps (almost) full weight
    assert (f[:, 45:] == 1.0).all()
    assert (background_weight_map(bg, 0.2, 0.1) == 1.0).all()  # dark background: reachable, untouched
    assert (background_weight_map(bg, 0.98, 1.0) == 1.0).all()
    mid = background_weight_map(bg, 0.675, 0.1)[64, 10]  # half-way up the ramp
    assert mid == pytest.approx(0.55, abs=0.01)
    assert mask.any()


def test_tone_weight_map_favours_dark_and_keeps_mean() -> None:
    mask = circle_mask(R)
    d = np.where(mask, np.linspace(0.0, 1.0, R)[None, :].repeat(R, 0), 0.0)
    tw = tone_weight_map(d, mask, 0.4)
    assert tw[~mask].max() == 0.0
    assert tw[mask].mean() == pytest.approx(1.0, abs=1e-5)
    assert tw[64, 120] > tw[64, 64] > tw[64, 8]  # darker target -> more weight
    np.testing.assert_array_equal(tone_weight_map(d, mask, 0.0), mask.astype(np.float32))


def test_preprocess_downweights_light_background_only() -> None:
    light = preprocess(_portrait(250), _cfg(tone_weight=0.0, face_importance=False))
    assert light.background is not None
    assert light.importance[64, 4] == pytest.approx(0.1, abs=0.02)
    assert light.importance[110, 64] == pytest.approx(1.0)
    dark = preprocess(_portrait(15, 200), _cfg(tone_weight=0.0, face_importance=False))
    assert dark.background is None and (dark.importance[dark.mask] == 1.0).all()
    off = preprocess(_portrait(250), _cfg(tone_weight=0.0, face_importance=False, background_weight=1.0))
    assert off.background is None and (off.importance[off.mask] == 1.0).all()
    # darkness itself is untouched by the weights
    np.testing.assert_array_equal(light.darkness, off.darkness)


def test_preprocess_invert_treats_dark_background_as_unreachable() -> None:
    t = preprocess(_portrait(5, 180), _cfg(tone_weight=0.0, face_importance=False, invert=True))
    assert t.background is not None and t.importance[64, 4] < 0.2


def test_face_crop_prefers_confident_face_over_larger_false_positive() -> None:
    # white-background Newton: a coat fold is detected 5% larger than the face, at low confidence
    rgb = load_image(DATA / "Isaac_Newton_whitebackground.png")
    x, y, side = face_crop_box(rgb, 2.6)
    assert y < 100 and side > 500  # head and shoulders, not the coat


def _rgba_png(path: Path, bg_alpha: int = 0) -> np.ndarray:
    """Dark 'portrait' on a mid-gray background whose alpha is `bg_alpha` (subject opaque)."""
    rgb = _portrait(128, 40)
    alpha = np.where(rgb[..., 0] == 40, 255, bg_alpha).astype(np.uint8)
    from PIL import Image

    Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(path)
    return alpha


def test_load_alpha(tmp_path: Path) -> None:
    from PIL import Image

    from stringart.generator.preprocess import load_alpha

    alpha = _rgba_png(tmp_path / "cut.png")
    a = load_alpha(tmp_path / "cut.png")
    assert a is not None and a.dtype == np.float32 and a.shape == (R, R)
    np.testing.assert_allclose(a, alpha / 255.0)
    _rgba_png(tmp_path / "opaque.png", bg_alpha=255)
    assert load_alpha(tmp_path / "opaque.png") is None  # RGBA but fully opaque: no information
    Image.fromarray(_portrait(128)).save(tmp_path / "rgb.png")
    assert load_alpha(tmp_path / "rgb.png") is None


def test_alpha_marks_background_whatever_its_color(tmp_path: Path) -> None:
    alpha = _rgba_png(tmp_path / "cut.png")
    cfg = _cfg(tone_weight=0.0, face_importance=False)  # alpha_background_weight defaults to 0
    t = preprocess(tmp_path / "cut.png", cfg)  # path: alpha read from the file
    assert t.background is not None
    assert t.importance[64, 4] == pytest.approx(0.0, abs=1e-3)  # transparent -> composited white, ignored
    assert t.importance[110, 64] == pytest.approx(1.0)
    # an explicit alpha wins over detection: the opaque mid-gray background is not "light"
    rgb = _portrait(128, 40)
    assert preprocess(rgb, cfg).background is None
    t2 = preprocess(rgb, cfg, alpha=alpha.astype(np.float32) / 255.0)
    assert t2.background is not None and t2.importance[64, 4] == pytest.approx(0.0, abs=1e-3)
    half = preprocess(
        rgb,
        _cfg(tone_weight=0.0, face_importance=False, alpha_background_weight=0.5),
        alpha=alpha.astype(np.float32) / 255.0,
    )
    assert half.importance[64, 4] == pytest.approx(0.5, abs=1e-3)
    with pytest.raises(ValueError, match="alpha shape"):
        preprocess(rgb, cfg, alpha=np.ones((10, 10), dtype=np.float32))


def test_on_black_undoes_white_composite() -> None:
    from stringart.generator.preprocess import _on_black

    fg = np.array([[[200, 100, 50]]], dtype=np.uint8)
    a = np.array([[0.5]], dtype=np.float32)
    on_white = np.rint(fg * 0.5 + 255 * 0.5).astype(np.uint8)
    np.testing.assert_allclose(_on_black(on_white, a), [[[100, 50, 25]]], atol=1)


def test_find_faces_retries_and_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    import stringart.generator.preprocess as pre

    seen: list[tuple[int, int, float]] = []

    def fake(gray: np.ndarray) -> tuple:
        seen.append((*gray.shape, float(gray.mean())))
        return ((10, 20, 30, 30),) if len(seen) == 4 else ()  # found on the last retry only

    monkeypatch.setattr(pre, "detect_faces", fake)
    rgb = np.full((1280, 960, 3), 255, dtype=np.uint8)
    alpha = np.zeros((1280, 960), dtype=np.float32)
    faces = pre.find_faces(rgb, alpha)
    # tries: 480 white, 480 black, 640 white, 640 black (k = 0.5)
    assert [s[:2] for s in seen] == [(480, 360), (480, 360), (640, 480), (640, 480)]
    assert seen[1][2] == 0.0 and seen[0][2] == 1.0  # black-backed cutout vs white composite
    assert faces == ((20, 40, 60, 60),)  # back in source pixels
    seen.clear()
    assert pre.find_faces(rgb) == () and len(seen) == 2  # no alpha: only the white image, two sizes


def test_faces_in_square_maps_source_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    import stringart.generator.preprocess as pre

    monkeypatch.setattr(pre, "detect_faces", lambda gray: ())
    monkeypatch.setattr(pre, "find_faces", lambda rgb, alpha=None: ((300, 200, 100, 100), (5, 5, 10, 10)))
    rgb = np.zeros((800, 800, 3), dtype=np.uint8)
    sq = np.zeros((R, R, 3), dtype=np.uint8)
    faces = pre._faces_in_square(rgb, sq, (200, 100, 400), R, None)
    k = R / 400
    assert faces == ((round(100 * k), round(100 * k), round(100 * k), round(100 * k)),)  # outside one dropped


def test_ui_resolve_crop_uses_alpha(monkeypatch: pytest.MonkeyPatch) -> None:
    import stringart.generator.preprocess as pre
    from stringart.ui import logic

    got = {}

    def fake(rgb: np.ndarray, scale: float, alpha: np.ndarray | None = None) -> tuple[int, int, int]:
        got["alpha"] = alpha
        return (0, 0, 10)

    monkeypatch.setattr(pre, "face_crop_box", fake)
    a = np.ones((20, 20), dtype=np.float32)
    assert logic.resolve_crop(np.zeros((20, 20, 3), np.uint8), "face", alpha=a) == (0, 0, 10)
    assert got["alpha"] is a


def test_alpha_background_dark_composites_on_black(tmp_path: Path) -> None:
    _rgba_png(tmp_path / "cut.png")
    light = preprocess(tmp_path / "cut.png", _cfg(tone_weight=0.0, face_importance=False))
    dark = preprocess(
        tmp_path / "cut.png", _cfg(tone_weight=0.0, face_importance=False, alpha_background="dark")
    )
    assert light.darkness[64, 4] == pytest.approx(0.0, abs=1e-6)  # white board
    assert dark.darkness[64, 4] == pytest.approx(1.0, abs=0.01)  # black: threads are rewarded there
    np.testing.assert_allclose(light.darkness[110, 60:68], dark.darkness[110, 60:68], atol=0.05)  # subject
    assert dark.importance[64, 4] == pytest.approx(0.3, abs=1e-3)  # dark default weight
    assert light.importance[64, 4] == pytest.approx(0.0, abs=1e-3)
    both = _cfg(tone_weight=0.0, face_importance=False, alpha_background="dark", alpha_background_weight=1.0)
    assert preprocess(tmp_path / "cut.png", both).importance[64, 4] == pytest.approx(1.0)


def test_cutout_background_weight_defaults() -> None:
    from stringart.config import PreprocessConfig

    assert PreprocessConfig().cutout_background_weight() == 0.0
    assert PreprocessConfig(alpha_background="dark").cutout_background_weight() == 0.3
    custom = PreprocessConfig(alpha_background="dark", alpha_background_weight=0.5)
    assert custom.cutout_background_weight() == 0.5
    with pytest.raises(ValueError):
        PreprocessConfig(alpha_background="grey")
