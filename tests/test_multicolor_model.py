"""Task 5.12: multi-channel colour-filter darkness model; monochrome is the special case."""

import numpy as np
import pytest

from stringart.config import GeneratorConfig, ThreadConfig, load_generator_config
from stringart.generator.darkness import (
    MIN_FILTER_BACKGROUND_LUMINANCE,
    check_light_background,
    compose_filter_rgb,
    compose_rgb,
    filter_strength,
    hex_to_linear_rgb,
    relative_luminance,
    render_brightness,
    render_transmission,
)
from stringart.geometry.lines import line_pixels
from stringart.geometry.pins import pin_positions_for_image

R, N = 96, 60
ALPHA = 0.3


def _path(seed: int, k: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [0]
    while len(seq) < k:
        j = int(rng.integers(N))
        if j != seq[-1]:
            seq.append(j)
    return np.array(seq)


@pytest.mark.parametrize("radius", [0.0, 1.2])
def test_black_thread_is_bitwise_monochrome(radius: float) -> None:
    xy = pin_positions_for_image(N, R)
    seq = _path(1)
    b = render_brightness(xy, seq, R, ALPHA, radius)
    t = render_transmission(xy, [(seq, "#000000")], R, ALPHA, radius)
    for ch in range(3):
        assert np.array_equal(t[ch], b)
    bg = "#f7f5ef"
    assert np.array_equal(compose_filter_rgb(t, bg), compose_rgb(b, "#000000", bg))


def test_red_thread_on_white_filters_green_and_blue() -> None:
    xy = np.array([[10.0, 20.0], [80.0, 20.0]])  # one horizontal line through pixel centres
    t = render_transmission(xy, [([0, 1], "#ff0000")], R, ALPHA)
    idx, cov = line_pixels(10.0, 20.0, 80.0, 20.0, R)
    p = np.unravel_index(idx, (R, R))
    assert np.all(t[0] == 1.0)  # red light passes a red thread
    expect = 1.0 - np.minimum(ALPHA * cov.astype(np.float64), 1.0)
    np.testing.assert_allclose(t[1][p], expect, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t[2][p], expect, rtol=0, atol=1e-12)
    rgb = compose_filter_rgb(t, "#ffffff")
    y, x = 20, 40
    assert rgb[y, x, 0] == 255 and rgb[y, x, 1] == rgb[y, x, 2] < 255
    assert tuple(rgb[60, 40]) == (255, 255, 255)


def test_filter_is_order_independent_and_multiplies_threads() -> None:
    xy = pin_positions_for_image(N, R)
    a, b = (_path(2), "#c0392b"), (_path(3), "#2e86c1")
    ab = render_transmission(xy, [a, b], R, ALPHA)
    ba = render_transmission(xy, [b, a], R, ALPHA)
    np.testing.assert_allclose(ab, ba, rtol=1e-12)
    prod = render_transmission(xy, [a], R, ALPHA) * render_transmission(xy, [b], R, ALPHA)
    np.testing.assert_allclose(ab, prod, rtol=1e-12)


def test_filter_strength_and_luminance() -> None:
    np.testing.assert_array_equal(filter_strength("#000000"), [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(filter_strength("#ffffff"), [0.0, 0.0, 0.0])
    s = filter_strength("#1d2433")
    np.testing.assert_allclose(s, 1.0 - hex_to_linear_rgb("#1d2433"))
    assert relative_luminance("#ffffff") == pytest.approx(1.0)
    assert relative_luminance("#000000") == 0.0
    with pytest.raises(ValueError, match="shape"):
        render_transmission(pin_positions_for_image(N, R), [([0, 5], np.ones(2))], R, ALPHA)


def test_dark_background_is_refused_for_multicolor() -> None:
    check_light_background("#f7f5ef")
    with pytest.raises(ValueError, match="light board face"):
        check_light_background("#202020")
    assert relative_luminance("#777777") < MIN_FILTER_BACKGROUND_LUMINANCE  # mid grey is too dark
    ok = ThreadConfig(colors=["#000000", "#C0392B"])
    assert ok.colors == ["#000000", "#C0392B"]
    assert GeneratorConfig(thread={"colors": ["#C0392B"]}).thread.colors == ["#c0392b"]
    with pytest.raises(ValueError, match="light board face"):
        GeneratorConfig(thread={"background": "#1a1a1a", "colors": ["#ffffff", "#c0392b"]})
    # monochrome may keep a dark board (white thread, preprocess.invert)
    assert GeneratorConfig(thread={"background": "#1a1a1a", "color": "#ffffff"}).thread.colors == []


def test_default_config_is_monochrome() -> None:
    from pathlib import Path

    cfg = load_generator_config(Path("configs/generator/default.yaml"))
    assert cfg.thread.colors == []


# ---------------------------------------------------------------- colour target, shared background policy


def _color_cutout(path, size: int = 160) -> None:
    """Red disc 'subject' on a transparent background (PNG with alpha)."""
    from PIL import Image

    yy, xx = np.mgrid[:size, :size]
    subject = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size / 4) ** 2
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = (60, 200, 90)  # whatever colour the removed background had
    rgba[subject, :3] = (190, 40, 30)
    rgba[..., 3] = np.where(subject, 255, 0)
    Image.fromarray(rgba, mode="RGBA").save(path)


def _pre_cfg(colors: list[str], **pre: object) -> GeneratorConfig:
    base = {"auto_crop": "center", "face_importance": False, "clahe": False}
    base.update(pre)
    return GeneratorConfig(resolution=64, thread={"colors": colors}, preprocess=base)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_multicolor_shares_the_background_weighting(tmp_path, mode: str) -> None:
    from stringart.generator.preprocess import filter_target, preprocess

    _color_cutout(tmp_path / "cut.png")
    mono = preprocess(tmp_path / "cut.png", _pre_cfg([], alpha_background=mode))
    color = preprocess(tmp_path / "cut.png", _pre_cfg(["#000000", "#c0392b"], alpha_background=mode))
    assert mono.color is None and color.color is not None
    # same importance map: removed background low (light 0, dark 0.3), subject full
    assert np.array_equal(color.importance, mono.importance)
    assert np.array_equal(color.darkness, mono.darkness)
    bg = color.background
    assert bg is not None and bg.any()
    # background away from the protected outline band (docs/03 §2)
    inner_bg = bg & color.mask & (np.hypot(*np.mgrid[-32:32, -32:32]) > 24)
    w_bg = color.importance[inner_bg].max()
    if mode == "light":
        assert w_bg == 0.0
    else:
        assert 0.0 < w_bg < color.importance[~bg & color.mask].min()
    t = filter_target(color, "#f7f5ef")
    assert t.shape == (3, 64, 64) and t.min() >= 0.0 and t.max() <= 1.0
    c = 32  # subject centre: red passes, green / blue are filtered
    assert t[0, c, c] > 0.4 and t[1, c, c] < 0.1 and t[2, c, c] < 0.1
    if mode == "light":  # removed background composited on white: bare board, not the old green
        assert np.all(t[:, inner_bg] == 1.0)
    else:  # treated as dark: black
        assert np.all(t[:, inner_bg] < 0.01)
    assert np.all(t[:, ~color.mask] == 1.0)


def test_light_background_without_alpha_is_downweighted_in_color_too() -> None:
    from stringart.generator.preprocess import preprocess

    rgb = np.full((160, 160, 3), 245, dtype=np.uint8)
    rgb[50:110, 55:105] = (150, 40, 30)
    mono = preprocess(rgb, _pre_cfg([]))
    color = preprocess(rgb, _pre_cfg(["#000000", "#c0392b"]))
    assert color.background is not None
    assert np.array_equal(color.importance, mono.importance)


def test_processed_color_keeps_hue_and_follows_the_tone_curve() -> None:
    from stringart.generator.preprocess import luma, processed_brightness, processed_color

    gray = np.repeat(np.linspace(0, 255, 64, dtype=np.uint8)[None, :, None], 3, axis=2).repeat(64, axis=0)
    cfg = _pre_cfg(["#000000"])
    np.testing.assert_allclose(processed_color(gray, cfg)[..., 1], srgb(luma(gray)), atol=1e-6)
    cfg_g = _pre_cfg(["#000000"], gamma=2.0)
    lin = processed_color(gray, cfg_g)
    np.testing.assert_allclose(lin[..., 0], srgb(processed_brightness(gray, cfg_g)), atol=1e-6)


def srgb(v):
    from stringart.generator.darkness import srgb_to_linear

    return srgb_to_linear(v)


def test_filter_target_needs_color() -> None:
    from stringart.generator.preprocess import filter_target, preprocess

    t = preprocess(np.full((64, 64, 3), 128, dtype=np.uint8), _pre_cfg([]))
    with pytest.raises(ValueError, match="thread.colors"):
        filter_target(t, "#ffffff")
