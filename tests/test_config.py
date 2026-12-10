from pathlib import Path

import pytest

from stringart.config import (
    ConfigError,
    GeneratorConfig,
    load_generator_config,
    save_generator_config,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = ROOT / "configs" / "generator" / "default.yaml"


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_default_yaml() -> None:
    cfg = load_generator_config(DEFAULT_YAML)
    assert cfg.num_pins == 200
    assert cfg.line_weight == 46
    assert cfg.thread_opacity == pytest.approx(46 / 255)
    assert cfg.board.pin_numbering.direction == "ccw"
    assert cfg.board.pin_numbering.first_index == 1
    assert cfg.preprocess.clahe is True
    assert cfg.thread.color == "#1d2433"


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    cfg = load_generator_config(_write(tmp_path, ""))
    assert cfg == GeneratorConfig()


def test_partial_nested_section_keeps_other_defaults(tmp_path: Path) -> None:
    cfg = load_generator_config(_write(tmp_path, "board:\n  diameter_mm: 400\n"))
    assert cfg.board.diameter_mm == 400
    assert cfg.board.pin_numbering.start_angle_deg == 270


def test_wrong_type_reports_field_and_value(tmp_path: Path) -> None:
    path = _write(tmp_path, "num_pins: abc\npreprocess:\n  gamma: fast\n")
    with pytest.raises(ConfigError) as exc:
        load_generator_config(path)
    msg = str(exc.value)
    assert str(path) in msg
    assert "2 error(s)" in msg
    assert "num_pins" in msg and "'abc'" in msg
    assert "preprocess.gamma" in msg and "'fast'" in msg


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"num_pin: unknown key"):
        load_generator_config(_write(tmp_path, "num_pin: 200\n"))


@pytest.mark.parametrize(
    "text, field",
    [
        ("score_mode: best\n", "score_mode"),
        ("algorithm: genetic\n", "algorithm"),
        ("line_weight: 300\n", "line_weight"),
        ("line_weight: 0\n", "line_weight"),
        ("num_pins: 200.5\n", "num_pins"),
        ("thread:\n  color: navy\n", "thread.color"),
        ("board:\n  pin_numbering:\n    direction: left\n", "board.pin_numbering.direction"),
        ("random_sample: -1\n", "random_sample"),
    ],
)
def test_invalid_values(tmp_path: Path, text: str, field: str) -> None:
    with pytest.raises(ConfigError, match=rf"- {field}:"):
        load_generator_config(_write(tmp_path, text))


def test_cross_field_checks(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="start_pin"):
        load_generator_config(_write(tmp_path, "num_pins: 100\nstart_pin: 100\n"))
    with pytest.raises(ConfigError, match="min_distance"):
        load_generator_config(_write(tmp_path, "num_pins: 20\nmin_distance: 15\n"))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_generator_config(tmp_path / "nope.yaml")


def test_bad_yaml_and_non_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Cannot parse YAML"):
        load_generator_config(_write(tmp_path, "num_pins: [1, 2\n"))
    with pytest.raises(ConfigError, match="mapping at top level"):
        load_generator_config(_write(tmp_path, "- 1\n- 2\n"))


def test_overrides_flat_dotted_and_none() -> None:
    cfg = load_generator_config(
        DEFAULT_YAML,
        overrides={"num_pins": 240, "max_lines": None, "board.diameter_mm": 600},
    )
    assert cfg.num_pins == 240
    assert cfg.max_lines == 4000
    assert cfg.board.diameter_mm == 600
    assert cfg.board.pin_numbering.first_index == 1


def test_override_wrong_type_is_reported() -> None:
    with pytest.raises(ConfigError, match=r"with overrides line_weight[\s\S]*line_weight"):
        load_generator_config(DEFAULT_YAML, overrides={"line_weight": "heavy", "seed": None})


def test_colors_normalized_and_roundtrip(tmp_path: Path) -> None:
    cfg = load_generator_config(_write(tmp_path, "thread:\n  color: '#AABBCC'\n"))
    assert cfg.thread.color == "#aabbcc"
    out = tmp_path / "saved.yaml"
    save_generator_config(cfg, out)
    assert load_generator_config(out) == cfg


PRESETS = sorted((ROOT / "configs" / "generator").glob("*.yaml"))


@pytest.mark.parametrize("path", PRESETS, ids=[p.name for p in PRESETS])
def test_all_generator_presets_load(path: Path) -> None:
    cfg = load_generator_config(path)
    if path.stem.startswith("portrait_"):
        assert cfg.num_pins == int(path.stem.split("_")[1])
        assert cfg.preprocess.auto_crop == "face"


def test_portrait_presets_exist() -> None:
    names = {p.name for p in PRESETS}
    for n in (200, 240, 300, 360, 400):
        assert f"portrait_{n}.yaml" in names
