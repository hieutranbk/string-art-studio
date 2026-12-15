"""Task 5.14: joint (line, colour) greedy, one continuous thread per colour, colour metrics."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stringart.config import GeneratorConfig
from stringart.generator.darkness import render_transmission
from stringart.generator.metrics import compute_color_metrics
from stringart.generator.multicolor import (
    color_error,
    multicolor_preview,
    prefix_sequences,
    render_multicolor,
    solve_multicolor,
    start_pins,
)
from stringart.generator.palette import THREAD_COLORS
from stringart.generator.preprocess import PIN_MARGIN_PX, preprocess
from stringart.geometry.pins import pin_positions_for_image

R, N = 96, 60
COLORS = [THREAD_COLORS[n] for n in ("black", "red", "blue")]


def _rgb(name: str) -> tuple[int, int, int]:
    c = THREAD_COLORS[name]
    return tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))


def _cfg(**kw: object) -> GeneratorConfig:
    base: dict[str, object] = {
        "num_pins": N,
        "resolution": R,
        "min_distance": 6,
        "max_lines": 400,
        "line_weight": 70,
        "recent_pins_window": 3,
        "thread": {"background": "#ffffff", "colors": COLORS},
        "preprocess": {"auto_crop": "center", "face_importance": False, "clahe": False},
    }
    base.update(kw)
    return GeneratorConfig(**base)


@pytest.fixture(scope="module")
def image(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Soft black / red / blue regions in a disc subject, transparent background."""
    size = 192
    yy, xx = np.mgrid[:size, :size]
    subject = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (0.45 * size) ** 2
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[subject & (yy < size // 3), :3] = _rgb("red")
    rgba[subject & (yy >= size // 3) & (xx < size // 2), :3] = _rgb("blue")
    rgba[subject & (yy >= 2 * size // 3) & (xx >= size // 2), :3] = (60, 60, 60)
    rgba[..., 3] = np.where(subject, 255, 0)
    path = tmp_path_factory.mktemp("mc") / "rgb.png"
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


@pytest.fixture(scope="module")
def solved(image: Path):
    cfg = _cfg()
    target = preprocess(image, cfg)
    return cfg, target, solve_multicolor(target, cfg)


def test_each_colour_is_one_continuous_thread(solved) -> None:
    cfg, _, res = solved
    assert res.colors == tuple(COLORS)
    assert [s[0] for s in res.sequences] == start_pins(cfg, 3) == [0, 20, 40]
    assert sum(res.lines_per_color()) == res.num_lines == len(res.gains) <= cfg.max_lines
    assert all(n > 0 for n in res.lines_per_color())
    for seq in res.sequences:
        for a, b in zip(seq[:-1], seq[1:], strict=True):
            assert min(abs(a - b), N - abs(a - b)) >= cfg.min_distance
        pairs = {frozenset(p) for p in zip(seq[:-1], seq[1:], strict=True)}
        assert len(pairs) == len(seq) - 1  # a colour never repeats a pair
    np.testing.assert_allclose(res.transmission, render_multicolor(res, cfg))


def test_delta_e_decreases_monotonically_with_lines(solved) -> None:
    cfg, target, res = solved
    bg = cfg.thread.background
    checkpoints = [0, 25, 50, 100, 200, res.num_lines]
    de = [
        compute_color_metrics(target, render_multicolor(res, cfg, lines=n), bg).delta_e for n in checkpoints
    ]
    assert all(a > b for a, b in zip(de[:-1], de[1:], strict=True)), de
    assert de[-1] < 0.5 * de[0]
    final = compute_color_metrics(target, res.transmission, bg)
    assert final.delta_e == pytest.approx(de[-1]) and final.ssim_l > 0.3


def test_gains_equal_the_error_drop_with_pin_centres(image: Path) -> None:
    cfg = _cfg(pin_contact="center", max_lines=150, stop_when_no_gain=False)
    target = preprocess(image, cfg)
    res = solve_multicolor(target, cfg)
    before = color_error(target, np.ones((3, R, R)), cfg)
    after = color_error(target, res.transmission, cfg)
    assert res.gains.sum() == pytest.approx(before - after, rel=1e-9)


def test_colours_go_where_they_belong(solved) -> None:
    cfg, _, res = solved
    xy = pin_positions_for_image(N, R, cfg.board.pin_numbering, PIN_MARGIN_PX)
    red = render_transmission(xy, [(res.sequences[1], COLORS[1])], R, cfg.thread_opacity)
    # red thread absorbs green / blue: more in the red (top) band than in the blue (lower left) one
    top, lower_left = (slice(15, 28), slice(30, 66)), (slice(45, 60), slice(15, 40))
    assert (1 - red[1][top]).mean() > 2 * (1 - red[1][lower_left]).mean()


def test_prefix_and_preview(solved) -> None:
    cfg, _, res = solved
    pre = prefix_sequences(res, 10)
    assert sum(len(s) - 1 for s in pre) == 10
    assert np.all(render_multicolor(res, cfg, lines=0) == 1.0)
    img = multicolor_preview(res, cfg, size=2 * R)
    assert img.shape == (2 * R, 2 * R, 3) and img.dtype == np.uint8


def test_needs_colours_and_matching_resolution(image: Path) -> None:
    cfg = _cfg()
    target = preprocess(image, cfg)
    with pytest.raises(ValueError, match="at least one"):
        solve_multicolor(target, cfg, colors=[])
    with pytest.raises(ValueError, match="resolution"):
        solve_multicolor(target, _cfg(resolution=64))
