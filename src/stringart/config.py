"""Pydantic config models loaded from YAML.

Spec: docs/02 §5, docs/03, docs/04, configs/generator/*.yaml, configs/scene/*.yaml.
Roadmap tasks 1.1 (GeneratorConfig), 2.2 (SceneConfig).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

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
    pin_diameter_mm: float = Field(1.5, gt=0, description="Nail shank: thread length, tangent contact")
    pin_numbering: PinNumbering = Field(default_factory=PinNumbering)


class ThreadConfig(_Strict):
    """Thread and board face colors."""

    color: str = Field("#1d2433", pattern=HEX_COLOR_PATTERN)
    width_mm: float = Field(0.15, gt=0)
    background: str = Field("#f7f5ef", pattern=HEX_COLOR_PATTERN)
    colors: list[Annotated[str, Field(pattern=HEX_COLOR_PATTERN)]] = Field(
        default_factory=list,
        description="multicolor palette (colour-filter model, docs/03 §3.2; solver from task 5.14); "
        "empty = monochrome `color`",
    )

    @model_validator(mode="after")
    def _light_background_for_colors(self) -> ThreadConfig:
        if self.colors:
            from stringart.generator.darkness import check_light_background

            check_light_background(self.background)
        return self


ALPHA_BACKGROUND_WEIGHTS = {"light": 0.0, "dark": 0.3}
"""Default importance of a removed background per `alpha_background` (measured, docs/benchmarks.md)."""


class PreprocessConfig(_Strict):
    """Image preprocessing options (docs/03 §2)."""

    gamma: float = Field(1.0, gt=0)
    clahe: bool = True
    invert: bool = False
    remove_background: bool = False
    face_importance: bool = True
    importance_strength: float = Field(2.0, ge=0)
    background_weight: float = Field(
        0.1,
        ge=0,
        le=1,
        description="importance of a detected light, uniform background (connected to the rim); "
        "1 = off. Chords must cross it, so full weight starves the subject of lines (docs/03 §2)",
    )
    alpha_background: Literal["light", "dark"] = Field(
        "light",
        description="background-removed PNG: treat the removed background as light (white board, "
        "best SSIM) or dark (black: chords crossing it are rewarded, light hair / skin stand out)",
    )
    alpha_background_weight: float | None = Field(
        None,
        ge=0,
        le=1,
        description="importance of the removed background (alpha < 0.5); None = by alpha_background: "
        "light 0 (ignored), dark 0.3 (must weigh something to reward chords); docs/benchmarks.md",
    )

    def cutout_background_weight(self) -> float:
        """alpha_background_weight, or its default for alpha_background."""
        if self.alpha_background_weight is not None:
            return self.alpha_background_weight
        return ALPHA_BACKGROUND_WEIGHTS[self.alpha_background]

    tone_weight: float = Field(
        0.4,
        ge=0,
        le=1.2,
        description="importance *= max(B_target, 0.03)^-tone_weight: error is computed in linear light, "
        "where light areas dominate; 1.17 ~ sRGB error, 0 = off (docs/03 §2)",
    )
    auto_crop: Literal["center", "face"] = "face"  # 'face' falls back to center when no face found
    face_crop_scale: float = Field(2.6, ge=1.0, description="Square side = scale * detected face size")


MAX_PINS = 600  # product limit (user decision 2026-12-14): larger boards are neither supported nor tested


class LinearConfig(_Strict):
    """Generator v2 (`algorithm: linear`, docs/09 §A): candidate set and log-domain matrix."""

    max_candidates: int = Field(
        0, ge=0, description="0 = every pin pair allowed by min_distance; else a seeded random subset"
    )
    memory_limit_mb: float = Field(2048.0, gt=0, description="refuse to build a larger line matrix")
    log_eps: float = Field(1e-3, gt=0, lt=1, description="target brightness floor before taking -log")
    max_iter: int = Field(300, ge=1, description="relaxed solve: FISTA iterations at most")
    tol: float = Field(1e-6, ge=0, description="relaxed solve: stop when the relative decrease is below")


class RefineConfig(_Strict):
    """Local search on the exact model (`generator/refine.py`, docs/09 §A.2.3); greedy and linear."""

    max_rounds: int = Field(20, ge=0, description="drop / add / swap rounds at most")
    time_budget_s: float = Field(60.0, ge=0, description="stop refining after this many seconds")
    swap_candidates: int = Field(2000, ge=0, description="best additions tried as swaps per round")
    swap_pool: int = Field(64, ge=1, description="most removable lines re-checked for each swap")
    after_greedy: bool = Field(
        True,
        description="greedy: refine its lines, then re-thread them (euler.py) within max_lines; default "
        "since task 5.5 (+0.005-0.007 SSIM, +0.013-0.015 face SSIM for ~6-9 s, docs/benchmarks.md)",
    )


class MulticolorConfig(_Strict):
    """Stringing order of a multicolor result (docs/03 §3.5, schema v2 `order`)."""

    parts: int = Field(4, ge=1, description="split each colour's path into at most this many parts")
    min_part_lines: int = Field(60, ge=1, description="a part has at least this many lines")


class GeneratorConfig(_Strict):
    """All generator parameters (docs/03). Pin indices are 0-based."""

    num_pins: int = Field(200, ge=3, le=MAX_PINS, description="at most MAX_PINS (600) pins")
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
    pin_contact: Literal["tangent", "center"] = Field(
        "tangent",
        description="tangent: lines touch the nail flanks (board.pin_diameter_mm, docs/03 §3.1); "
        "center: pin centres",
    )

    board: BoardConfig = Field(default_factory=BoardConfig)
    thread: ThreadConfig = Field(default_factory=ThreadConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    linear: LinearConfig = Field(default_factory=LinearConfig)
    refine: RefineConfig = Field(default_factory=RefineConfig)
    multicolor: MulticolorConfig = Field(default_factory=MulticolorConfig)

    seed: int = 42

    @property
    def thread_opacity(self) -> float:
        """Thread alpha in [0, 1] used by the shared darkness model (docs/03 §3)."""
        return self.line_weight / 255.0

    def pin_radius_px(self, circle_radius_px: float) -> float:
        """Nail radius in px for a pin circle of `circle_radius_px` (0 when `pin_contact` is center)."""
        if self.pin_contact == "center":
            return 0.0
        return self.board.pin_diameter_mm / self.board.diameter_mm * circle_radius_px

    @field_validator("thread", mode="after")
    @classmethod
    def _lowercase_colors(cls, v: ThreadConfig) -> ThreadConfig:
        return v.model_copy(
            update={
                "color": v.color.lower(),
                "background": v.background.lower(),
                "colors": [c.lower() for c in v.colors],
            }
        )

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


# Recommended line weight by pin count at resolution 600 (presets portrait_200..400, then measured on
# Tesla / Einstein / Taylor Swift at 600 pins, docs/benchmarks.md "Số đinh 600-1000"). Pin counts stop at
# MAX_PINS = 600.
_WEIGHT_BY_PINS = ((100, 44), (200, 40), (400, 32), (600, 28))
MIN_DISTANCE_SHARE = 0.075  # min_distance ~ 7.5% of the pins (presets: 15 / 200 ... 30 / 400)


def recommended_generator_params(num_pins: int) -> dict[str, int]:
    """max_lines, line_weight, min_distance that suit `num_pins` (resolution 600).

    Derived from the tuned portrait presets: ~10 more lines per extra pin (4500 at 200, 6500 at 400),
    lighter threads as the pins get denser, min_distance = 7.5% of the pins."""
    n = int(num_pins)
    xs, ys = zip(*_WEIGHT_BY_PINS, strict=True)
    weight = int(round(float(_interp(n, xs, ys))))
    lines = int(round(max(4500 + 10 * (n - 200), 1500), -2))
    dist = int(min(max(round(MIN_DISTANCE_SHARE * n), 1), max(n // 2, 1)))
    return {"max_lines": lines, "line_weight": weight, "min_distance": dist}


def pin_gap_mm(num_pins: int, diameter_mm: float, pin_diameter_mm: float) -> float:
    """Free gap between neighbouring pins on the physical board (mm; < 0 = the pins overlap)."""
    import math

    return math.pi * diameter_mm / max(int(num_pins), 1) - pin_diameter_mm


def min_board_diameter_mm(num_pins: int, pin_diameter_mm: float, gap_share: float = 1.0) -> float:
    """Smallest board diameter leaving a gap of `gap_share` x the pin diameter between pins."""
    import math

    return int(num_pins) * pin_diameter_mm * (1.0 + gap_share) / math.pi


def _interp(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    if x <= xs[0]:
        return ys[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys, strict=True), zip(xs[1:], ys[1:], strict=True), strict=True):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


def load_generator_config(path: Path, overrides: Mapping[str, Any] | None = None) -> GeneratorConfig:
    """Load and validate a generator YAML config; overrides use dotted keys (e.g. 'board.diameter_mm')."""
    path = Path(path)
    used = sorted(k for k, v in (overrides or {}).items() if v is not None)
    source = f"{path} with overrides {', '.join(used)}" if used else str(path)
    return generator_config_from_dict(load_yaml(path), overrides, source=source)


def save_generator_config(cfg: GeneratorConfig, path: Path) -> None:
    """Write a config back to YAML (round-trips through load_generator_config)."""
    Path(path).write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True), "utf-8")


# ====================================================================== scene (docs/04)


class OutputConfig(_Strict):
    """Video frame size and encoding (docs/04 §9)."""

    width: int = Field(1080, gt=0, multiple_of=2)
    height: int = Field(1920, gt=0, multiple_of=2)
    fps: float = Field(30.0, gt=0)
    crf: int = Field(19, ge=0, le=51)


class BackgroundConfig(_Strict):
    """Layer 1: table. 'texture' uses `file`, or procedural wood (`wood_style`) if no file is found."""

    type: Literal["solid", "texture"] = "solid"
    color: str = Field("#ebe7df", pattern=HEX_COLOR_PATTERN)
    file: Path | None = None
    wood_style: Literal["light_oak", "whitewash", "honey_pine", "teak", "walnut", "rustic_barn"] = "light_oak"
    grain: Literal["vertical", "horizontal"] = "vertical"
    fallback_color: str | None = Field(
        None, pattern=HEX_COLOR_PATTERN, description="Overrides the wood color"
    )
    seed: int = 7


class BoardSceneConfig(_Strict):
    """Layers 2-4: shadow, board face, rim. `diameter_px` is the outer diameter (rim included)."""

    diameter_px: float = Field(900.0, gt=0)
    center: tuple[float, float] = (540.0, 1060.0)
    face_color: str = Field("#f7f5ef", pattern=HEX_COLOR_PATTERN)
    face_noise: float = Field(0.008, ge=0, le=0.2, description="MDF-like noise amplitude (0..1)")
    rim_color: str = Field("#efe3c2", pattern=HEX_COLOR_PATTERN)
    rim_width_px: float = Field(34.0, ge=0)
    shadow: bool = True
    shadow_blur_px: float = Field(25.0, ge=0)
    shadow_offset_px: tuple[float, float] = (5.0, 8.0)  # light from the upper left (pins, hand)
    shadow_opacity: float = Field(0.3, ge=0, le=1)


class PinsSceneConfig(_Strict):
    """Layers 4 (labels) and 6 (nail heads), docs/04 §4."""

    style: Literal["brass_nail", "silver_nail"] = "brass_nail"
    radius_px: float = Field(3.2, gt=0)
    inset_px: float = Field(8.0, ge=0, description="Pin circle radius = rim inner radius - inset")
    labels_every: int = Field(5, ge=0, description="0 = no labels")
    label_font: Path | None = None
    label_size_px: float = Field(14.0, gt=0)
    label_color: str = Field("#6b5a3e", pattern=HEX_COLOR_PATTERN)
    highlight: dict[int, str] = Field(default_factory=dict, description="1-based label -> '#rrggbb'")

    @field_validator("highlight")
    @classmethod
    def _check_highlight(cls, v: dict[int, str]) -> dict[int, str]:
        bad = {k: c for k, c in v.items() if not re.match(HEX_COLOR_PATTERN, c)}
        if bad:
            raise ValueError(f"highlight colors must be '#rrggbb': {bad}")
        return v


class ThreadSceneConfig(_Strict):
    """Thread look in the video (tasks 2.3, 2.6). `color` None = use the sequence file's thread color."""

    color: str | None = Field(None, pattern=HEX_COLOR_PATTERN)
    tangent_offset: bool = True
    jitter: float = Field(0.03, ge=0, le=0.5, description="per-line brightness variation (+-)")
    opacity_jitter: float = Field(0.05, ge=0, le=0.5, description="per-line opacity variation (+-)")
    fresh_vibration: bool = True
    seed: int = 0
    free_end_to_spool: bool = False


NailStyle = Literal["natural", "nude_pink", "classic_red", "french", "glitter", "pastel", "custom"]
BraceletStyle = Literal["none", "silver_chain", "gold_bangle", "pearl_beads", "red_string"]


class HandStyleConfig(_Strict):
    """Look of the craftsman hand: nail polish, bracelet, ring (docs/04 §5.2)."""

    nails: NailStyle = "natural"
    nail_color: str | None = Field(None, pattern=HEX_COLOR_PATTERN, description="polish for nails: custom")
    bracelet: BraceletStyle = "none"
    ring: bool = False
    seed: int = 0

    @model_validator(mode="after")
    def _custom_needs_color(self) -> HandStyleConfig:
        if self.nails == "custom" and self.nail_color is None:
            raise ValueError("hands.style.nails = custom needs hands.style.nail_color")
        return self


class HandPhasesConfig(_Strict):
    """Share of one line's duration spent in each gesture phase (docs/04 §5.1)."""

    tug: float = Field(0.15, ge=0, le=1)
    carry: float = Field(0.60, gt=0, le=1)
    wrap: float = Field(0.25, ge=0, le=1)

    @model_validator(mode="after")
    def _sum_to_one(self) -> HandPhasesConfig:
        if abs(self.tug + self.carry + self.wrap - 1.0) > 1e-6:
            raise ValueError("hands.phases tug + carry + wrap must be 1")
        return self


class HandShadowConfig(_Strict):
    """Hand drop shadow (docs/04 §2 layer 9, §5.7)."""

    offset: tuple[float, float] = (8.0, 12.0)
    blur_px: float = Field(12.0, ge=0)
    opacity: float = Field(0.35, ge=0, le=1)


class HandsConfig(_Strict):
    """Layers 9-10: the craftsman's threading hand (docs/04 §5.8)."""

    enabled: bool = False
    sprites_dir: Path = Path("assets/hands")
    model: str = "young_female"
    style: HandStyleConfig = Field(default_factory=HandStyleConfig)
    handedness: Literal["right", "left"] = "right"
    switch_hands: bool = False
    switch_hysteresis_deg: float = Field(20.0, ge=0)
    shoulder_anchors: dict[Literal["left", "right"], tuple[float, float]] = Field(
        default_factory=lambda: {"left": (-260.0, 1900.0), "right": (1340.0, 1900.0)}
    )
    scale: float = Field(0.15, gt=0, le=1, description="hand width / board diameter")
    relight: bool = Field(
        True,
        description="relight relightable (v2) sprites for the scene light, opposite shadow.offset "
        "(task 5.8); false: the light baked into the sprites turns with the hand",
    )
    max_turn_deg_s: float = Field(240.0, gt=0)
    phases: HandPhasesConfig = Field(default_factory=HandPhasesConfig)
    wrap_radius_px: float = Field(11.0, gt=0)
    feed_every_lines: int = Field(0, ge=0)
    spring_tau_s: float = Field(0.1, gt=0)
    motion_blur_samples: int = Field(5, ge=1)
    fast_mode: Literal["timelapse", "sweep", "fade"] = Field(
        "timelapse",
        description="timelapse: real-time gestures sampled at the video frames (docs/04 §5.5); "
        "sweep / fade: the hand glides along the rim on fast lines (fade: and fades out)",
    )
    real_seconds_per_line: float = Field(
        5.0, gt=0, description="timelapse: time the craftsman really takes per line (before fatigue)"
    )
    spool_anchor: tuple[float, float] = (1180.0, 2100.0)
    support_hand: bool = False
    support_min_dist_px: float = Field(260.0, ge=0)
    shadow: HandShadowConfig = Field(default_factory=HandShadowConfig)
    seed: int = 0

    @model_validator(mode="after")
    def _one_hand_per_side(self) -> HandsConfig:
        if self.support_hand and self.switch_hands:
            raise ValueError(
                "hands.support_hand cannot be combined with hands.switch_hands (two same-side hands)"
            )
        return self


OverlayPosition = Literal[
    "top_left", "top_right", "top_center", "bottom_left", "bottom_right", "bottom_center"
]


class OverlayConfig(_Strict):
    """Layer 11 (docs/04 §8, task 3.8): counter, progress bar, title, watermark; each switchable."""

    counter: bool = False
    progress_bar: bool = False
    title: str | None = None
    watermark: str | None = None
    counter_format: str = Field(
        "Bước {step} / {total} · Đinh {pin_from} → {pin_to}",
        description="placeholders: {step} {total} {pin_from} {pin_to}",
    )
    thousands_sep: str = "."
    counter_position: OverlayPosition = "top_left"
    font: Path | None = Field(None, description="TTF/OTF file; default: Segoe UI / Roboto / Arial")
    color: str = Field("#ffffff", pattern=HEX_COLOR_PATTERN)
    backdrop_color: str = Field("#000000", pattern=HEX_COLOR_PATTERN)
    backdrop_opacity: float = Field(0.35, ge=0, le=1)
    margin_px: float = Field(40.0, ge=0)
    counter_size_px: float = Field(34.0, gt=0)
    title_size_px: float = Field(64.0, gt=0)
    title_s: float = Field(3.0, ge=0, description="title shown (with fades) during the first seconds")
    watermark_size_px: float = Field(26.0, gt=0)
    watermark_opacity: float = Field(0.6, ge=0, le=1)
    bar_height_px: float = Field(6.0, ge=0)
    bar_color: str = Field("#ffffff", pattern=HEX_COLOR_PATTERN)
    bar_opacity: float = Field(0.85, ge=0, le=1)

    @field_validator("counter_format")
    @classmethod
    def _known_placeholders(cls, v: str) -> str:
        try:
            v.format(step="1", total="2", pin_from=1, pin_to=2)
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"overlay.counter_format: unknown or bad placeholder ({e})") from e
        return v


class CameraConfig(_Strict):
    """docs/04 §6 (task 2.7)."""

    intro_zoom: float = Field(1.0, ge=1.0, le=4.0)
    intro_pan: bool = False
    intro_focus_deg: float = Field(
        255.0, description="rim point the intro starts on (math angle, 270 = bottom)"
    )
    intro_pan_deg: float = Field(30.0, description="pan along the rim during the zoomed part (+ = ccw)")
    intro_focus_first_pin: bool = Field(
        True, description="with hands: start the intro on the first pin, where the knot is tied"
    )
    intro_hold_portion: float = Field(0.5, ge=0, le=1, description="share of the intro spent zoomed in")
    handheld_noise_px: float = Field(0.0, ge=0)
    handheld_rot_deg: float = Field(0.0, ge=0)
    outro_push_in: float = Field(1.0, ge=1.0)


class ViewConfig(_Strict):
    """3/4 tilted view (task 5.10, docs/04 §6.1): a pinhole camera tilted `tilt_deg` from the vertical
    looks at the board centre from the bottom of the frame. The flat scene (positions in the yaml are
    the top-down layout) is warped onto the screen by the table-plane homography; the hand uses sprites
    rendered from the same tilt. 0 = top-down (default)."""

    tilt_deg: float = Field(0.0, ge=0.0, le=60.0)
    fov_deg: float = Field(20.0, ge=5.0, le=80.0, description="vertical field of view of the camera")


class PostConfig(_Strict):
    """Layer 12 post effects (task 2.7)."""

    vignette: float = Field(0.0, ge=0, le=1)
    grain: float = Field(0.0, ge=0, le=1)
    warmth: float = Field(0.0, ge=-1, le=1)


class RampConfig(_Strict):
    """Speed profile 'ramp' (docs/04 §7.1)."""

    slow_lines: int = Field(12, ge=0)
    slow_seconds_per_line: float = Field(0.25, ge=0)
    accel_portion: float = Field(0.15, ge=0, le=1, description="fraction of the drawing TIME")
    end_slow_lines: int = Field(5, ge=0)
    cruise_slowdown: float = Field(
        1.0, gt=0, le=1, description="cruise speed at its end / at its start (< 1: front-loads the lines)"
    )


class HoldConfig(_Strict):
    """Pause at a progress mark (docs/04 §7.1)."""

    at_progress: float = Field(ge=0, le=1)
    seconds: float = Field(gt=0)


class SpeedSegment(_Strict):
    """speed_profile 'segments': a share of the lines drawn at a fixed seconds-per-line (docs/04 §7.1)."""

    portion: float | None = Field(None, gt=0, le=1, description="share of the lines (0..1); None = the rest")
    seconds_per_line: float = Field(gt=0)


class FatigueConfig(_Strict):
    """Human pace (docs/04 §7.1, timelapse): per-line speed variation of a tiring craftsman.

    Line durations are multiplied by a factor of mean 1 and renormalised, so the total stays the same."""

    amount: float = Field(0.0, ge=0, le=2, description="log-std of the slow speed drift (0 = metronome)")
    period_lines: float = Field(60.0, gt=0, description="correlation length of the drift, in lines")
    jitter: float = Field(0.0, ge=0, le=2, description="log-std of the independent per-line variation")
    tiring: float = Field(0.0, ge=0, le=5, description="the last lines are this much slower than the first")
    rest_every_lines: float = Field(0.0, ge=0, description="mean lines between short rests (0 = none)")
    rest_lines: float = Field(4.0, ge=0, description="a rest lasts this many average line durations")
    seed: int = 0

    @property
    def active(self) -> bool:
        """Whether any variation is on."""
        return bool(self.amount or self.jitter or self.tiring or (self.rest_every_lines and self.rest_lines))


class TimingConfig(_Strict):
    """Draw Speed (docs/04 §7, task 2.4). The frame rate comes from `output.fps`."""

    intro_s: float = Field(2.0, ge=0)
    outro_s: float = Field(3.0, ge=0)
    mode: Literal["target_duration", "lines_per_second", "realtime"] = "target_duration"
    target_duration_s: float = Field(24.0, gt=0)
    lines_per_second: float = Field(150.0, gt=0)
    speed_profile: Literal["constant", "ramp", "custom", "segments"] = "ramp"
    ramp: RampConfig = Field(default_factory=RampConfig)
    custom_curve: list[tuple[float, float]] = Field(
        default_factory=list,
        description="speed_profile custom: [progress 0..1, relative speed > 0] points, linearly interpolated",
    )
    realtime_seconds_per_line: float = Field(1.5, gt=0, description="mode realtime: constant time per line")
    holds: list[HoldConfig] = Field(default_factory=list)
    color_change_s: float = Field(
        3.5,
        ge=0,
        description="multicolor (schema v2): pause between colour parts while the hand ties off the old "
        "thread, leaves and ties the new one on (docs/04 §3.3); counted in target_duration_s",
    )
    fatigue: FatigueConfig = Field(default_factory=FatigueConfig)
    segments: list[SpeedSegment] = Field(
        default_factory=list,
        description="speed_profile segments: consecutive shares of the lines with their seconds per line",
    )

    @model_validator(mode="after")
    def _check_custom(self) -> TimingConfig:
        if self.speed_profile == "segments":
            segs = self.segments
            if not segs:
                raise ValueError("speed_profile 'segments' needs at least one entry in timing.segments")
            if any(s.portion is None for s in segs[:-1]):
                raise ValueError("timing.segments: only the last segment may omit 'portion' (= the rest)")
            fixed = sum(s.portion or 0.0 for s in segs)
            if fixed > 1.0 + 1e-6:
                raise ValueError(f"timing.segments portions add up to {fixed:.3f} > 1")
        if self.speed_profile == "custom":
            pts = self.custom_curve
            if len(pts) < 2:
                raise ValueError(
                    "speed_profile 'custom' needs custom_curve with >= 2 [progress, speed] points"
                )
            xs = [x for x, _ in pts]
            if xs != sorted(xs) or xs[0] > 0 or xs[-1] < 1 or any(not 0 <= x <= 1 for x in xs):
                raise ValueError("custom_curve progress must be sorted and span 0..1")
            if any(s <= 0 for _, s in pts):
                raise ValueError("custom_curve speeds must be > 0")
        return self


class AudioConfig(_Strict):
    """Soundtrack (docs/04 §8.1): a tick each time the thread is hooked on a pin + background music."""

    enabled: bool = False
    sfx: bool = Field(
        True, description="Tick at every hook (rustle when hooks are faster than max_ticks_per_s)"
    )
    sfx_gain_db: float = Field(-8.0, le=12)
    tick_file: Path | None = Field(
        None, description="Tick sound file (any format ffmpeg reads); default: synthesised"
    )
    pitch_jitter: float = Field(0.1, ge=0, lt=0.5, description="Random pitch change per tick (0.1 = ±10 %)")
    max_ticks_per_s: float = Field(
        14.0, gt=0, description="Above this hook rate ticks thin out, rustle fades in"
    )
    rustle_gain_db: float = Field(-22.0, le=12)
    music: Path | None = Field(None, description="Background music file (looped / cut to the video)")
    music_gain_db: float = Field(-14.0, le=12)
    music_loop: bool = True
    music_fade_in_s: float = Field(0.5, ge=0)
    music_fade_out_s: float = Field(2.0, ge=0)
    sample_rate: int = Field(48000, ge=8000, le=192000)
    bitrate_kbps: int = Field(192, ge=32, le=512)
    seed: int = 0


class SceneConfig(_Strict):
    """A scene preset (configs/scene/*.yaml, docs/04 §10)."""

    output: OutputConfig = Field(default_factory=OutputConfig)
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    board: BoardSceneConfig = Field(default_factory=BoardSceneConfig)
    pins: PinsSceneConfig = Field(default_factory=PinsSceneConfig)
    thread: ThreadSceneConfig = Field(default_factory=ThreadSceneConfig)
    hands: HandsConfig = Field(default_factory=HandsConfig)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    view: ViewConfig = Field(default_factory=ViewConfig)
    post: PostConfig = Field(default_factory=PostConfig)
    timing: TimingConfig = Field(default_factory=TimingConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)

    @model_validator(mode="after")
    def _check_board(self) -> SceneConfig:
        if self.board.rim_width_px + self.pins.inset_px >= self.board.diameter_px / 2:
            raise ValueError("board.rim_width_px + pins.inset_px must be smaller than the board radius")
        return self


def load_scene_config(path: Path, overrides: Mapping[str, Any] | None = None) -> SceneConfig:
    """Load and validate a scene YAML (dotted-key overrides); asset paths are relative to the cwd."""
    path = Path(path)
    raw = load_yaml(path)
    if overrides:
        raw = _apply_overrides(raw, overrides)
    try:
        return SceneConfig.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(format_validation_error(err, path)) from err
