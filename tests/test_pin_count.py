"""Configurable pin count (up to MAX_PINS = 600): recommended parameters, dense-board rendering."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from stringart.config import (
    MAX_PINS,
    PinNumbering,
    load_generator_config,
    load_scene_config,
    min_board_diameter_mm,
    pin_gap_mm,
    recommended_generator_params,
)
from stringart.render.scene import label_every, pin_radius, pin_spacing, scene_geometry

ROOT = Path(__file__).resolve().parents[1]


def test_recommendation_matches_the_tuned_presets() -> None:
    for n in (200, 400):
        cfg = load_generator_config(ROOT / f"configs/generator/portrait_{n}.yaml")
        rec = recommended_generator_params(n)
        assert rec == {
            "max_lines": cfg.max_lines,
            "line_weight": cfg.line_weight,
            "min_distance": cfg.min_distance,
        }
    recs = [recommended_generator_params(n) for n in (100, 300, 450, 600)]
    assert [r["max_lines"] for r in recs] == sorted(r["max_lines"] for r in recs)
    assert [r["line_weight"] for r in recs] == sorted((r["line_weight"] for r in recs), reverse=True)
    assert recommended_generator_params(600) == {"max_lines": 8500, "line_weight": 28, "min_distance": 45}
    for n in (3, 10, 60, MAX_PINS):  # always a valid config
        rec = recommended_generator_params(n)
        load_generator_config(ROOT / "configs/generator/default.yaml", {"num_pins": n, **rec})


def test_pin_count_is_capped_at_600() -> None:
    from stringart.config import ConfigError, GeneratorConfig

    assert MAX_PINS == 600 and GeneratorConfig(num_pins=600).num_pins == 600
    with pytest.raises(ValueError, match="600"):
        GeneratorConfig(num_pins=601)
    with pytest.raises(ConfigError, match="600"):
        load_generator_config(ROOT / "configs/generator/default.yaml", {"num_pins": 800})


def test_physical_pin_gap() -> None:
    assert pin_gap_mm(200, 500, 1.5) == pytest.approx(np.pi * 500 / 200 - 1.5)
    assert pin_gap_mm(600, 500, 1.5) < 1.5  # too dense to nail
    d = min_board_diameter_mm(600, 1.5)
    assert pin_gap_mm(600, d, 1.5) == pytest.approx(1.5)


def test_ui_pin_count_and_info() -> None:
    from stringart.ui import logic

    cfg = logic.generator_config("portrait_200", num_pins=600)
    assert (cfg.num_pins, cfg.max_lines, cfg.line_weight, cfg.min_distance) == (600, 8500, 28, 45)
    same = logic.generator_config("portrait_300", num_pins=300)  # the preset's own values stay
    assert same.line_weight == load_generator_config(ROOT / "configs/generator/portrait_300.yaml").line_weight
    explicit = logic.generator_config("portrait_200", 9000, 30, 50, num_pins=500, diameter_mm=1200)
    assert (explicit.max_lines, explicit.line_weight, explicit.min_distance) == (9000, 30, 50)
    assert explicit.board.diameter_mm == 1200
    assert "⚠️" in logic.pin_info(600, 500) and "580 mm" in logic.pin_info(600, 500)
    assert "⚠️" not in logic.pin_info(200, 500) and "7,85 mm" in logic.pin_info(200, 500)


def test_dense_boards_shrink_heads_and_space_labels() -> None:
    scene = load_scene_config(ROOT / "configs/scene/topdown_wood_vertical.yaml")
    g200 = scene_geometry(scene, 200, PinNumbering())
    assert pin_radius(scene, g200) == scene.pins.radius_px  # presets unchanged
    assert label_every(scene, g200) == scene.pins.labels_every
    for n in (400, 500, 600):
        g = scene_geometry(scene, n, PinNumbering())
        r = pin_radius(scene, g)
        assert 2 * r < pin_spacing(g)  # heads never merge
        every = label_every(scene, g)
        assert (
            every % scene.pins.labels_every == 0 and every * pin_spacing(g) >= 2.2 * scene.pins.label_size_px
        )
    assert label_every(scene, scene_geometry(scene, 600, PinNumbering())) == 10


def test_dense_board_static_layers_render() -> None:
    from stringart.render import preview_scene
    from stringart.render.scene import build_static_layers

    scene = preview_scene(load_scene_config(ROOT / "configs/scene/minimal_bg.yaml"))
    layers = build_static_layers(scene, MAX_PINS, PinNumbering(), 600)
    assert layers.geometry.pins_xy.shape == (MAX_PINS, 2)


def test_cli_pins_follow_the_recommendation(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from stringart.cli import app

    yy, xx = np.mgrid[0:64, 0:64]
    gray = (255 * np.clip(np.hypot(xx - 32, yy - 28) / 32, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    base = load_generator_config(ROOT / "configs/generator/default.yaml").model_dump(mode="json")
    base |= {"num_pins": 60, "resolution": 64, "max_lines": 200, "min_distance": 5, "recent_pins_window": 3}
    base["preprocess"] |= {"auto_crop": "center", "face_importance": False}
    cfg_file = tmp_path / "small.yaml"
    cfg_file.write_text(yaml.safe_dump(base), encoding="utf-8")
    r = CliRunner().invoke(
        app,
        [
            "generate",
            str(img),
            "-c",
            str(cfg_file),
            "-o",
            str(tmp_path),
            "--pins",
            "80",
            "--max-lines",
            "300",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "min_distance=6" in r.output and "line_weight=" in r.output and "max_lines=" not in r.output
    doc = (tmp_path / "blob.stringart.json").read_text(encoding="utf-8")
    assert '"num_pins": 80' in doc
