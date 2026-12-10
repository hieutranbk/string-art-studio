"""Pydantic config models loaded from YAML.

Spec: docs/02 §5, docs/03, configs/generator/*.yaml. Roadmap task 1.1.
SceneConfig / RenderConfig are added with the simulator tasks (phase 2).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

HEX_COLOR_PATTERN = r"^#[0-9a-fA-F]{6}$"


class ConfigError(ValueError):
    """Raised when a config file cannot be read or does not match the schema."""


class _Strict(BaseModel):
    """Base model: unknown keys are errors, assignments are re-validated."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class PinNumbering(_Strict):
    """How physical pin labels map to angles (docs/02 §4)."""

    start_angle_deg: float = 270.0
    direction: Literal["ccw", "cw"] = "ccw"
    first_index: Literal[0, 1] = 1


class BoardConfig(_Strict):
    """Physical circular board."""

    diameter_mm: float = Field(500.0, gt=0)
    pin_diameter_mm: float = Field(1.5, gt=0, description="Nail shank diameter, for thread length")
    pin_numbering: PinNumbering = Field(default_factory=PinNumbering)


class ThreadConfig(_Strict):
    """Thread and board face colors."""

    color: str = Field("#1d2433", pattern=HEX_COLOR_PATTERN)
    width_mm: float = Field(0.15, gt=0)
    background: str = Field("#f7f5ef", pattern=HEX_COLOR_PATTERN)


class PreprocessConfig(_Strict):
    """Image preprocessing options (docs/03 §2)."""

    gamma: float = Field(1.0, gt=0)
    clahe: bool = True
    invert: bool = False
    remove_background: bool = False
    face_importance: bool = True
    importance_strength: float = Field(2.0, ge=0)
    auto_crop: Literal["center", "face"] = "face"  # 'face' falls back to center when no face found
    face_crop_scale: float = Field(2.6, ge=1.0, description="Square side = scale * detected face size")


class GeneratorConfig(_Strict):
    """All generator parameters (docs/03). Pin indices are 0-based."""

    num_pins: int = Field(200, ge=3, le=2000)
    max_lines: int = Field(4000, ge=1)
    line_weight: int = Field(46, ge=1, le=255, description="0..255; thread_opacity = line_weight / 255")
    min_distance: int = Field(15, ge=1)
    resolution: int = Field(600, ge=32, le=4096, description="Working image side (px)")
    recent_pins_window: int = Field(20, ge=0)
    random_sample: int = Field(0, ge=0, description="0 = evaluate all target pins")
    stop_when_no_gain: bool = True
    patience: int = Field(50, ge=1)
    score_mode: Literal["sum", "mean", "two_phase"] = "sum"
    two_phase_split: float = Field(
        0.8, gt=0, lt=1, description="two_phase: fraction of max_lines scored with sum, rest with mean"
    )
    algorithm: Literal["greedy", "linear"] = "greedy"
    start_pin: int = Field(0, ge=0)

    board: BoardConfig = Field(default_factory=BoardConfig)
    thread: ThreadConfig = Field(default_factory=ThreadConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)

    seed: int = 42

    @property
    def thread_opacity(self) -> float:
        """Thread alpha in [0, 1] used by the shared darkness model (docs/03 §3)."""
        return self.line_weight / 255.0

    @field_validator("thread", mode="after")
    @classmethod
    def _lowercase_colors(cls, v: ThreadConfig) -> ThreadConfig:
        return v.model_copy(update={"color": v.color.lower(), "background": v.background.lower()})

    @model_validator(mode="after")
    def _check_pin_ranges(self) -> GeneratorConfig:
        if self.start_pin >= self.num_pins:
            raise ValueError(f"start_pin ({self.start_pin}) must be < num_pins ({self.num_pins}); 0-based")
        if self.min_distance > self.num_pins // 2:
            raise ValueError(
                f"min_distance ({self.min_distance}) must be <= num_pins // 2 ({self.num_pins // 2})"
            )
        return self


def format_validation_error(err: ValidationError, source: str | Path | None = None) -> str:
    """Render a pydantic ValidationError as one readable line per problem."""
    header = f"Invalid config{f' in {source}' if source else ''} ({err.error_count()} error(s)):"
    lines = [header]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        msg = e["msg"]
        if e["type"] != "extra_forbidden" and "input" in e and not isinstance(e["input"], dict):
            msg += f" (got {e['input']!r})"
        if e["type"] == "extra_forbidden":
            msg = "unknown key (typo?)"
        lines.append(f"  - {loc}: {msg}")
    return "\n".join(lines)


def _apply_overrides(data: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Merge overrides into data; dotted keys address nested sections, None values are skipped."""
    for key, value in overrides.items():
        if value is None:
            continue
        node = data
        *parents, leaf = key.split(".")
        for p in parents:
            child = node.get(p)
            if not isinstance(child, dict):
                child = {}
                node[p] = child
            node = child
        node[leaf] = value
    return data


def generator_config_from_dict(
    data: Mapping[str, Any] | None,
    overrides: Mapping[str, Any] | None = None,
    source: str | Path | None = None,
) -> GeneratorConfig:
    """Validate a raw mapping (e.g. parsed YAML) into a GeneratorConfig; raises ConfigError."""
    raw: dict[str, Any] = dict(data or {})
    if overrides:
        raw = _apply_overrides(raw, overrides)
    try:
        return GeneratorConfig.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(format_validation_error(err, source)) from err


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level must be a mapping (empty file -> {})."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ConfigError(f"Cannot parse YAML in {path}: {err}") from err
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config {path} must be a mapping at top level, got {type(data).__name__}")
    return data


def load_generator_config(path: Path, overrides: Mapping[str, Any] | None = None) -> GeneratorConfig:
    """Load and validate a generator YAML config; overrides use dotted keys (e.g. 'board.diameter_mm')."""
    path = Path(path)
    used = sorted(k for k, v in (overrides or {}).items() if v is not None)
    source = f"{path} with overrides {', '.join(used)}" if used else str(path)
    return generator_config_from_dict(load_yaml(path), overrides, source=source)


def save_generator_config(cfg: GeneratorConfig, path: Path) -> None:
    """Write a config back to YAML (round-trips through load_generator_config)."""
    Path(path).write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True), "utf-8")
