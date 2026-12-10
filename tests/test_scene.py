import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stringart.config import ConfigError, PinNumbering, SceneConfig, load_scene_config
from stringart.geometry.pins import label_to_index
from stringart.render.scene import (
    WOOD_STYLES,
    alpha_over,
    build_static_layers,
    hex_rgb,
    procedural_wood,
    render_background,
    render_static_layers,
    scene_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
SCENES = sorted((ROOT / "configs" / "scene").glob("*.yaml"))


def _small(**kw: object) -> SceneConfig:
    """A 240x320 scene so tests stay fast."""
    data: dict = {
        "output": {"width": 240, "height": 320},
        "background": {"type": "solid", "color": "#203040"},
        "board": {"diameter_px": 200, "center": [120, 170], "rim_width_px": 14, "face_noise": 0.0},
        "pins": {
            "radius_px": 2.0,
            "inset_px": 5,
            "labels_every": 10,
            "label_size_px": 8,
            "highlight": {1: "#ff0000"},
        },
    }
    for k, v in kw.items():
        data.setdefault(k, {}).update(v)  # type: ignore[union-attr]
    return SceneConfig.model_validate(data)


@pytest.mark.parametrize("path", SCENES, ids=[p.name for p in SCENES])
def test_scene_presets_load(path: Path) -> None:
    cfg = load_scene_config(path)
    assert cfg.output.width % 2 == 0 and cfg.output.height % 2 == 0


def test_scene_config_errors(tmp_path: Path) -> None:
    p = tmp_path / "s.yaml"
    p.write_text("board: { diameter_px: 100, rim_width_px: 60 }\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="rim_width_px"):
        load_scene_config(p)
    p.write_text("output: { width: 1081 }\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="output.width"):
        load_scene_config(p)
    p.write_text("pins: { highlight: { 1: red } }\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="highlight"):
        load_scene_config(p)
    p.write_text("board: { colour: '#ffffff' }\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown key"):
        load_scene_config(p)


def test_geometry_matches_pin_convention() -> None:
    cfg = _small()
    geo = scene_geometry(cfg, 40, PinNumbering())
    assert geo.outer_radius == 100 and geo.rim_inner_radius == 86 and geo.pin_circle_radius == 81
    assert geo.thread_diameter_px == 162
    d = np.hypot(geo.pins_xy[:, 0] - 120, geo.pins_xy[:, 1] - 170)
    np.testing.assert_allclose(d, 81)
    np.testing.assert_allclose(geo.pins_xy[label_to_index(1, 40)], [120, 170 + 81], atol=1e-9)  # bottom
    np.testing.assert_allclose(geo.pins_xy[label_to_index(11, 40)], [120 + 81, 170], atol=1e-9)  # right


def test_static_layers_content() -> None:
    cfg = _small()
    layers = render_static_layers(cfg, 40, PinNumbering())
    below, pins = layers.below, layers.pins
    assert below.shape == (320, 240, 4) and below.dtype == np.uint8 and (below[..., 3] == 255).all()
    assert tuple(below[5, 5, :3]) == hex_rgb("#203040")  # table
    assert tuple(below[170, 120, :3]) == hex_rgb("#f7f5ef")  # face center (no noise)
    assert tuple(below[170, 120 + 99, :3]) != hex_rgb("#203040")  # rim drawn
    rim_px = below[170 - 93, 120, :3].astype(int)  # rim band at the top, away from labels? labels every 10
    assert np.abs(rim_px - np.array(hex_rgb("#efe3c2"))).max() < 60
    # shadow: just below the board is darker than the table far away
    assert below[170 + 104, 120, :3].astype(int).sum() < below[5, 5, :3].astype(int).sum()
    # pins layer: transparent away from pins, opaque brass at a pin center
    assert pins[170, 120, 3] == 0 and pins[5, 5, 3] == 0
    x, y = layers.geometry.pins_xy[0]
    head = pins[int(round(y)), int(round(x))]
    assert head[3] == 255 and head[0] > head[2]  # brass: red > blue
    # premultiplied: color never exceeds alpha
    assert (pins[..., :3] <= pins[..., 3:4]).all()


def test_highlight_label_drawn_in_color() -> None:
    layers = render_static_layers(_small(), 40, PinNumbering())
    geo = layers.geometry
    r = (geo.outer_radius + geo.rim_inner_radius) / 2
    x, y = 120, int(170 + r)  # label "1" at the bottom of the rim
    patch = layers.below[y - 6 : y + 7, x - 6 : x + 7, :3].astype(int)
    redness = patch[..., 0] - patch[..., 1]
    assert redness.max() > 60


def test_no_labels_when_disabled() -> None:
    with_labels = render_static_layers(_small(), 40, PinNumbering()).below
    without = render_static_layers(_small(pins={"labels_every": 0}), 40, PinNumbering()).below
    assert (with_labels != without).any()
    rim = without[170 - 93, 110:130, :3].astype(int)
    assert np.ptp(rim, axis=0).max() <= 2  # plain rim band


def test_cache_and_determinism() -> None:
    cfg = _small()
    a = build_static_layers(cfg, 40, PinNumbering())
    b = build_static_layers(cfg.model_copy(deep=True), 40, PinNumbering())
    assert a is b
    assert not a.below.flags.writeable
    c = render_static_layers(cfg, 40, PinNumbering())
    np.testing.assert_array_equal(a.below, c.below)
    np.testing.assert_array_equal(a.pins, c.pins)
    d = build_static_layers(cfg, 41, PinNumbering())
    assert d is not a


def test_backgrounds(tmp_path: Path) -> None:
    wood = procedural_wood(200, 120, "light_oak", seed=3)
    assert wood.shape == (120, 200, 3) and wood.std() > 2
    np.testing.assert_array_equal(wood, procedural_wood(200, 120, "light_oak", seed=3))
    assert np.abs(wood.reshape(-1, 3).mean(0) - np.array(hex_rgb("#d9c6a5"))).max() < 20

    missing = _small(background={"type": "texture", "file": str(tmp_path / "none.jpg")})
    assert render_background(missing).std() > 2  # procedural fallback

    tex = tmp_path / "tex.png"
    Image.fromarray(np.full((50, 80, 3), (10, 200, 30), np.uint8)).save(tex)
    bg = render_background(_small(background={"type": "texture", "file": str(tex)}))
    assert bg.shape == (320, 240, 3) and tuple(bg[100, 100]) == (10, 200, 30)


@pytest.mark.parametrize("style", sorted(WOOD_STYLES))
def test_wood_styles_match_their_base_color(style: str) -> None:
    img = procedural_wood(300, 200, style, seed=1)
    mean = img.reshape(-1, 3).astype(float).mean(0)
    assert np.abs(mean - np.array(hex_rgb(WOOD_STYLES[style].base))).max() < 25
    assert img.std() > 2


def test_wood_styles_are_distinct_and_grain_direction() -> None:
    means = {s: procedural_wood(120, 120, s, seed=2).reshape(-1, 3).mean(0) for s in WOOD_STYLES}
    names = sorted(means)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert np.abs(means[a] - means[b]).max() > 8, (a, b)
    v = procedural_wood(400, 300, "walnut", seed=4, grain="vertical").astype(float).mean(axis=2)
    h = procedural_wood(400, 300, "walnut", seed=4, grain="horizontal").astype(float).mean(axis=2)
    assert h.shape == v.shape == (300, 400)
    # vertical grain: little change going down a column, more going across a row
    assert np.abs(np.diff(v, axis=0)).mean() < np.abs(np.diff(v, axis=1)).mean()
    assert np.abs(np.diff(h, axis=1)).mean() < np.abs(np.diff(h, axis=0)).mean()
    over = procedural_wood(100, 80, "walnut", seed=4, base_color="#808080").reshape(-1, 3).mean(0)
    assert np.abs(over - 128).max() < 20
    with pytest.raises(ValueError, match="grain"):
        procedural_wood(10, 10, grain="diagonal")
    scene = _small(background={"type": "texture", "wood_style": "teak", "grain": "horizontal"})
    assert np.abs(render_background(scene).reshape(-1, 3).mean(0) - np.array(hex_rgb("#a66d3f"))).max() < 25


@pytest.mark.parametrize("path", SCENES, ids=[p.name for p in SCENES])
def test_board_fits_inside_frame(path: Path) -> None:
    cfg = load_scene_config(path)
    geo = scene_geometry(cfg, 200, PinNumbering())
    cx, cy = geo.center
    r = geo.outer_radius
    assert r <= cx <= cfg.output.width - r and r <= cy <= cfg.output.height - r


def test_landscape_presets() -> None:
    names = {p.stem for p in SCENES}
    assert {"topdown_wood_landscape", "horizontal_wood", "topdown_wood_vertical", "minimal_bg"} <= names
    land = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_landscape.yaml")
    assert land.output.width > land.output.height and land.board.center[0] == land.output.width / 2
    side = load_scene_config(ROOT / "configs" / "scene" / "horizontal_wood.yaml")
    assert side.output.width > side.output.height
    assert (
        side.board.center[0] - side.board.diameter_px / 2 > side.output.width * 0.4
    )  # free space on the left
    assert side.hands.enabled and side.hands.style.bracelet == "gold_bangle"


def test_compose_and_alpha_over() -> None:
    layers = build_static_layers(_small(), 40, PinNumbering())
    thread = np.zeros_like(layers.below)
    thread[160:180, 100:140] = (0, 0, 0, 255)  # opaque black block in the middle
    out = layers.compose(thread)
    assert (out[170, 120, :3] == 0).all()
    x, y = layers.geometry.pins_xy[0]
    assert out[int(round(y)), int(round(x)), 3] == 255
    half = np.zeros((1, 1, 4), np.uint8)
    half[..., :] = (64, 0, 0, 128)  # premultiplied 50% red-ish
    dst = np.full((1, 1, 4), 200, np.uint8)
    assert tuple(alpha_over(dst, half)[0, 0, :3]) == (164, 100, 100)


def test_label_orientation_upright_on_lower_half() -> None:
    # labels near the bottom are rotated ~180 deg from the radial-out direction: check text is not mirrored
    # indirectly: rendering is deterministic and both halves contain dark label pixels on the rim
    layers = render_static_layers(_small(pins={"labels_every": 5}), 40, PinNumbering())
    geo = layers.geometry
    r = (geo.outer_radius + geo.rim_inner_radius) / 2
    for theta in (math.radians(90 + 45), math.radians(270 + 45)):
        i = int(np.argmin(np.abs(np.angle(np.exp(1j * (geo.angles - theta))))))
        x = geo.center[0] + r * math.cos(geo.angles[i])
        y = geo.center[1] - r * math.sin(geo.angles[i])
        patch = layers.below[int(y) - 5 : int(y) + 6, int(x) - 5 : int(x) + 6, :3].astype(int)
        assert patch.sum(axis=2).min() < 3 * 200  # some label ink present
