"""UI logic (task 4.1): presets, configs from widget values, crop, generate / render jobs.

Pure functions over numpy / pydantic, no Gradio import, so they are unit-tested directly; `app.py`
only wires them to widgets.
"""

from __future__ import annotations

import copy
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

from stringart.config import (
    GeneratorConfig,
    HandsConfig,
    SceneConfig,
    TimingConfig,
    load_generator_config,
    load_scene_config,
    min_board_diameter_mm,
    pin_gap_mm,
    recommended_generator_params,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATOR_DIR = REPO_ROOT / "configs" / "generator"
SCENE_DIR = REPO_ROOT / "configs" / "scene"
SPEED_DIR = SCENE_DIR / "speed"  # Draw Speed presets (timing only), reusable with any scene
OUTPUT_ROOT = Path("outputs") / "ui"
LIVE_PREVIEW_SIZE = 480
CropMode = Literal["face", "center", "manual"]
SpeedMode = Literal["preset", "duration", "seconds_per_line", "segments"]
BUILTIN_SCENES = (
    "horizontal_wood",
    "minimal_bg",
    "tilted_wood_34",
    "topdown_wood_landscape",
    "topdown_wood_vertical",
)
DEFAULT_SEGMENTS = [[25.0, 0.1], [25.0, 0.05], [2.0, 1.0], [None, 0.01]]  # [% of lines, s/line]


def list_presets(directory: Path) -> list[str]:
    """YAML preset names (file stems) in `directory`, sorted."""
    return sorted(p.stem for p in Path(directory).glob("*.yaml"))


def generator_presets() -> list[str]:
    """Generator presets in configs/generator (portrait_200 ... default)."""
    return list_presets(GENERATOR_DIR)


def scene_presets() -> list[str]:
    """Scene presets in configs/scene."""
    return list_presets(SCENE_DIR)


# ------------------------------------------------------------------------------------------- configs


def generator_config(
    preset: str,
    max_lines: int | None = None,
    line_weight: int | None = None,
    min_distance: int | None = None,
    gamma: float | None = None,
    clahe: bool | None = None,
    auto_crop: Literal["face", "center"] | None = None,
    num_pins: int | None = None,
    diameter_mm: float | None = None,
    algorithm: str | None = None,
    cutout_background: str | None = None,
    colors: list[str] | None = None,
) -> GeneratorConfig:
    """Generator preset + slider values (None keeps the preset value). `gamma` is the contrast slider
    (> 1 darker mid-tones), `clahe` the local contrast switch (docs/03 §2). With a `num_pins` other than
    the preset's, max_lines / line_weight / min_distance left at None follow
    `recommended_generator_params`. `algorithm` is an `ALGORITHMS` label or key (None keeps the
    preset's); `cutout_background` a `CUTOUT_BACKGROUNDS` label or key (background-removed PNGs).
    `colors`: multicolor palette ('#rrggbb', task 5.17); [] forces monochrome, None keeps the preset's."""
    if num_pins is not None:
        base = load_generator_config(GENERATOR_DIR / f"{preset}.yaml")
        if int(num_pins) != base.num_pins:
            rec = recommended_generator_params(int(num_pins))
            max_lines = rec["max_lines"] if max_lines is None else max_lines
            line_weight = rec["line_weight"] if line_weight is None else line_weight
            min_distance = rec["min_distance"] if min_distance is None else min_distance
    overrides = {
        "num_pins": None if num_pins is None else int(num_pins),
        "board.diameter_mm": None if diameter_mm is None else float(diameter_mm),
        "max_lines": None if max_lines is None else int(max_lines),
        "line_weight": None if line_weight is None else int(line_weight),
        "min_distance": None if min_distance is None else int(min_distance),
        "preprocess.gamma": None if gamma is None else float(gamma),
        "preprocess.clahe": clahe,
        "preprocess.auto_crop": auto_crop,
        "preprocess.alpha_background": cutout_background_key(cutout_background),
        "thread.colors": None if colors is None else list(colors),
        **algorithm_overrides(algorithm),
    }
    return load_generator_config(GENERATOR_DIR / f"{preset}.yaml", overrides)


COLOR_MODES = {
    "mono": "Một màu",
    "auto": "Nhiều màu: palette tự động",
    "manual": "Nhiều màu: tự chọn màu chỉ",
}
"""Thread colour mode of step 2 (task 5.17): key -> UI label."""
COLOR_PRESET_PREFIX = "color_"
"""Generator presets named color_* are tuned for multicolor: picking one switches to `auto`."""


def color_mode_key(choice: str | None) -> str:
    """UI choice (key or label of COLOR_MODES) -> key; None -> mono."""
    if choice is None:
        return "mono"
    for key, label in COLOR_MODES.items():
        if choice in (key, label):
            return key
    raise ValueError(f"unknown colour mode {choice!r}")


def preset_color_mode(preset: str) -> str:
    """Colour mode a generator preset suggests (color_* presets -> auto)."""
    return "auto" if preset.startswith(COLOR_PRESET_PREFIX) else "mono"


def thread_color_choices() -> list[tuple[str, str]]:
    """(label, name) of the named thread colours, for the manual palette picker."""
    from stringart.generator.palette import THREAD_COLORS

    return [(f"{name.replace('_', ' ')} ({hex_})", name) for name, hex_ in THREAD_COLORS.items()]


def pick_palette(
    image: Path,
    cfg: GeneratorConfig,
    crop: tuple[int, int, int] | None,
    mode: str,
    k: int = 4,
    names: list[str] | None = None,
):  # -> tuple[Palette, Target]
    """Palette for the colour mode: auto (`palette.auto_palette`, k threads incl. black, on the subject)
    or manual (`names` from `thread_color_choices`, black added first when missing). Returns
    (palette, colour target) - the target is reused by `palette_sheet`."""
    from stringart.generator.palette import manual_palette, palette_for_image

    key = color_mode_key(mode)
    if key == "mono":
        raise ValueError("palette needs a multicolor mode")
    pal, target = palette_for_image(Path(image), cfg, crop, int(k))
    if key == "auto":
        return pal, target
    chosen = [n for n in (names or []) if n]
    if not chosen:
        raise ValueError("chọn ít nhất một màu chỉ")
    if "black" not in chosen:
        chosen = ["black", *chosen]
    return manual_palette(chosen), target


def palette_sheet(target, palette, background: str, side: int = 360) -> np.ndarray:  # noqa: ANN001
    """Colour target | dithering into the palette, over the palette swatches -> uint8 RGB."""
    import cv2

    from stringart.generator.palette import dither_preview, swatches, target_preview_rgb

    def fit(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)

    row = np.hstack(
        [fit(target_preview_rgb(target, background)), fit(dither_preview(target, palette, background))]
    )
    return np.vstack([row, swatches(palette, row.shape[1], 40)])


def palette_text(palette) -> str:  # noqa: ANN001
    """One Markdown line naming the palette threads (and the dithering error of an auto palette)."""
    names = ", ".join(
        f"{n.replace('_', ' ')} `{c}`" for n, c in zip(palette.names, palette.colors, strict=True)
    )
    err = "" if palette.error is None else f" · lỗi dithering ΔE00 {palette.error:.1f}"
    return f"Palette {len(palette)} màu: {names}{err}"


CUTOUT_BACKGROUNDS = {"light": "Sáng (mặc định)", "dark": "Tối"}
"""Removed background of a PNG cutout (`preprocess.alpha_background`): key -> UI label."""


def cutout_background_key(choice: str | None) -> str | None:
    """UI choice (key or label of CUTOUT_BACKGROUNDS) -> config value; None stays None."""
    if choice is None:
        return None
    for key, label in CUTOUT_BACKGROUNDS.items():
        if choice in (key, label):
            return key
    raise ValueError(f"unknown cutout background {choice!r}")


ALGORITHMS = {
    "greedy": "Greedy (nhanh)",
    "greedy_refine": "Greedy + tinh chỉnh (chậm hơn ~10 s)",
    "linear": "Tối ưu tuyến tính v2 (chậm nhất)",
}


def algorithm_overrides(choice: str | None) -> dict[str, object]:
    """UI algorithm choice (key or label of ALGORITHMS) -> config overrides."""
    if choice is None:
        return {}
    key = next((k for k, v in ALGORITHMS.items() if choice in (k, v)), None)
    if key is None:
        raise ValueError(f"unknown algorithm {choice!r}")
    algo = "linear" if key == "linear" else "greedy"
    return {"algorithm": algo, "refine.after_greedy": key == "greedy_refine"}


def algorithm_choice(cfg: GeneratorConfig) -> str:
    """Label of ALGORITHMS for a config."""
    if cfg.algorithm == "linear":
        return ALGORITHMS["linear"]
    return ALGORITHMS["greedy_refine" if cfg.refine.after_greedy else "greedy"]


def pin_info(num_pins: int, diameter_mm: float, pin_diameter_mm: float = 1.5) -> str:
    """One line about the physical board: pin pitch / gap, and a warning when the pins are too dense."""
    import math

    n = int(num_pins)
    pitch = math.pi * float(diameter_mm) / max(n, 1)
    gap = pin_gap_mm(n, diameter_mm, pin_diameter_mm)

    def vn(x: float, fmt: str = ".2f") -> str:
        return format(x, fmt).replace(".", ",")

    msg = (
        f"Khung {vn(diameter_mm, 'g')} mm, {n} đinh ⌀{vn(pin_diameter_mm, 'g')} mm: "
        f"đinh cách nhau {vn(pitch)} mm (khe {vn(gap)} mm)."
    )
    if gap < pin_diameter_mm:
        need = math.ceil(min_board_diameter_mm(n, pin_diameter_mm) / 10) * 10
        msg += f" ⚠️ Quá dày để đóng đinh thật: nên dùng khung ≥ {need} mm hoặc ít đinh hơn."
    return msg


def _repo_path(p: Path | None) -> Path | None:
    """Relative asset path -> absolute under the repo root (the UI may run from any folder)."""
    if p is None or Path(p).is_absolute():
        return p
    cand = REPO_ROOT / p
    return cand if cand.exists() else Path(p).resolve()


def scene_config(
    preset: str,
    speed_mode: SpeedMode = "preset",
    duration_s: float | None = None,
    seconds_per_line: float | None = None,
    human_pace: bool | None = None,
    preview: bool = False,
    segments: list | None = None,
    absolute_paths: bool = True,
    hand: HandChoice | None = None,
    layout: str | None = None,
    background: BackgroundChoice | None = None,
    timing_base: dict | None = None,
    audio: AudioChoice | None = None,
) -> SceneConfig:
    """Step 3 of the UI: a scene assembled from parts (docs/04 §10).

    The scene preset gives everything; then `layout` (frame / board / hand placement of a built-in
    layout), `background` (wood or plain table), `hand` (craftsman hand) and the Draw Speed replace
    their part. `timing_base` (a Draw Speed preset, `load_speed_preset`) replaces the preset's timing
    before the speed choice below:
    - preset: the base timing as is (scene preset or Draw Speed preset);
    - duration: total video length `duration_s` (the preset's speed profile fits into it);
    - seconds_per_line: every line takes `seconds_per_line` on average (constant speed, video length
      follows the number of lines);
    - segments: table rows [% of the lines, seconds per line] (`parse_segments`), video length follows.
    `hand` (task 4.1 feedback) sets the craftsman hand: on/off, handedness, nails, bracelet, ring.
    `human_pace` switches the fatigue pace (uneven lines, rests) on / off; None keeps the preset.
    `preview` = half resolution, 15 fps (as `render --preview`).
    `audio` (task 4.3) sets the soundtrack: pin ticks on / off and a background music file."""
    from stringart.render import preview_scene

    overrides: dict[str, object] = {}
    if speed_mode == "duration":
        if not duration_s or duration_s <= 0:
            raise ValueError("duration must be > 0 s")
        overrides |= {"timing.mode": "target_duration", "timing.target_duration_s": float(duration_s)}
    elif speed_mode == "seconds_per_line":
        if not seconds_per_line or seconds_per_line <= 0:
            raise ValueError("seconds per line must be > 0")
        overrides |= {
            "timing.mode": "realtime",
            "timing.realtime_seconds_per_line": float(seconds_per_line),
            "timing.speed_profile": "constant",
        }
    elif speed_mode == "segments":
        overrides |= {
            "timing.mode": "realtime",
            "timing.speed_profile": "segments",
            "timing.segments": parse_segments(segments or []),
        }
    if timing_base is not None:  # first: the dotted speed overrides refine it
        overrides = {"timing": copy.deepcopy(dict(timing_base))} | overrides
    cfg = load_scene_config(SCENE_DIR / f"{preset}.yaml", overrides)
    if human_pace is not None:
        fatigue = cfg.timing.fatigue
        if human_pace and not fatigue.active:
            fatigue = fatigue.model_copy(
                update={"amount": 0.2, "jitter": 0.12, "tiring": 0.1, "rest_every_lines": 400.0}
            )
        elif not human_pace:
            fatigue = type(fatigue)(seed=fatigue.seed)
        cfg = cfg.model_copy(update={"timing": cfg.timing.model_copy(update={"fatigue": fatigue})})
    if layout is not None:
        cfg = apply_layout(cfg, layout)
    if background is not None:
        cfg = apply_background(cfg, background)
    if hand is not None:
        cfg = apply_hand_choice(cfg, hand)
    if audio is not None:
        cfg = apply_audio_choice(cfg, audio)
    if not absolute_paths:
        return preview_scene(cfg) if preview else cfg
    cfg = cfg.model_copy(
        update={
            "background": cfg.background.model_copy(update={"file": _repo_path(cfg.background.file)}),
            "pins": cfg.pins.model_copy(update={"label_font": _repo_path(cfg.pins.label_font)}),
            "hands": cfg.hands.model_copy(update={"sprites_dir": _repo_path(cfg.hands.sprites_dir)}),
            "overlay": cfg.overlay.model_copy(update={"font": _repo_path(cfg.overlay.font)}),
            "audio": cfg.audio.model_copy(
                update={"tick_file": _repo_path(cfg.audio.tick_file), "music": _repo_path(cfg.audio.music)}
            ),
        }
    )
    return preview_scene(cfg) if preview else cfg


# ------------------------------------------------------------------------------- layout, background

LAYOUTS = {  # key -> (label, built-in preset whose frame / board / hand placement it uses)
    "topdown_vertical": ("Nhìn từ trên xuống, dọc 9:16", "topdown_wood_vertical"),
    "topdown_landscape": ("Nhìn từ trên xuống, ngang 16:9, khung giữa", "topdown_wood_landscape"),
    "horizontal": ("Ngang 16:9, khung lệch phải (chừa chỗ chữ bên trái)", "horizontal_wood"),
}
LAYOUT_CHOICES = [("Giữ theo preset cảnh", "preset")] + [(v[0], k) for k, v in LAYOUTS.items()]
WOOD_CHOICES = [
    ("Sồi sáng", "light_oak"),
    ("Gỗ quét vôi trắng", "whitewash"),
    ("Thông vàng mật ong", "honey_pine"),
    ("Gỗ tếch", "teak"),
    ("Óc chó (walnut) sẫm", "walnut"),
    ("Gỗ kho cũ (rustic)", "rustic_barn"),
]


def _layout_key(cfg: SceneConfig) -> tuple:
    return (cfg.output.width, cfg.output.height, tuple(cfg.board.center), cfg.board.diameter_px)


def layout_of(cfg: SceneConfig) -> str:
    """The built-in layout a scene uses ("preset" when its frame / board match none of them)."""
    key = _layout_key(cfg)
    for name, (_, preset) in LAYOUTS.items():
        if _layout_key(load_scene_config(SCENE_DIR / f"{preset}.yaml")) == key:
            return name
    return "preset"


def apply_layout(cfg: SceneConfig, layout: str) -> SceneConfig:
    """Frame size, board position / size / rim and the hand placement (shoulder, spool, hand size) of
    a built-in layout; colours, pins, hand style, camera, timing... stay. "preset" = unchanged."""
    if layout in (None, "preset"):
        return cfg
    if layout not in LAYOUTS:
        raise ValueError(f"bố cục không hợp lệ: {layout}")
    ref = load_scene_config(SCENE_DIR / f"{LAYOUTS[layout][1]}.yaml")
    output = cfg.output.model_copy(update={"width": ref.output.width, "height": ref.output.height})
    board = cfg.board.model_copy(
        update={
            "center": ref.board.center,
            "diameter_px": ref.board.diameter_px,
            "rim_width_px": ref.board.rim_width_px,
        }
    )
    hands = cfg.hands.model_copy(
        update={
            "shoulder_anchors": dict(ref.hands.shoulder_anchors),
            "spool_anchor": ref.hands.spool_anchor,
            "scale": ref.hands.scale,
        }
    )
    return cfg.model_copy(update={"output": output, "board": board, "hands": hands})


@dataclass
class BackgroundChoice:
    """Table under the board: wood (procedural grain) or a plain colour."""

    kind: Literal["texture", "solid"] = "texture"
    wood_style: str = "light_oak"
    grain: Literal["vertical", "horizontal"] = "vertical"
    color: str = "#ebe7df"

    @classmethod
    def from_scene(cls, cfg: SceneConfig) -> BackgroundChoice:
        """The choice a scene preset already makes."""
        b = cfg.background
        return cls(b.type, b.wood_style, b.grain, b.color)


def apply_background(cfg: SceneConfig, bg: BackgroundChoice) -> SceneConfig:
    """Background part of the scene. A chosen wood is the procedural one (any texture file is dropped,
    so the selected wood style shows)."""
    upd: dict[str, object] = {"type": bg.kind, "color": bg.color or cfg.background.color}
    if bg.kind == "texture":
        upd |= {"wood_style": bg.wood_style, "grain": bg.grain, "file": None}
    return cfg.model_copy(update={"background": cfg.background.model_copy(update=upd)})


def scene_preview(cfg: SceneConfig, width: int = 480) -> np.ndarray:
    """Small still of the assembled scene: table, board, rim and pins (no thread, no hand)."""
    from stringart.config import PinNumbering
    from stringart.render import scale_scene
    from stringart.render.scene import build_static_layers
    from stringart.render.view import TiltView

    small = scale_scene(cfg, width / cfg.output.width)
    view = TiltView.from_scene(small)  # 3/4 tilted scenes: the flat layout seen by the camera
    plane = small if view is None else view.plane_scene(small)
    rgba = build_static_layers(plane, 200, PinNumbering(), 600).compose()
    if view is not None:
        rgba = view.warp(rgba)
    return np.ascontiguousarray(rgba[..., :3])


# ------------------------------------------------------------------------------- Draw Speed presets


def speed_presets(directory: Path = SPEED_DIR) -> list[str]:
    """Saved Draw Speed presets (configs/scene/speed/*.yaml)."""
    return list_presets(directory) if Path(directory).is_dir() else []


def load_speed_preset(name: str, directory: Path = SPEED_DIR) -> TimingConfig:
    """A Draw Speed preset: the `timing` part of a scene, reusable with any scene."""
    import yaml

    path = Path(directory) / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return TimingConfig.model_validate(data.get("timing", data))


def save_speed_preset(name: str, timing: TimingConfig, directory: Path = SPEED_DIR) -> Path:
    """Write configs/scene/speed/<name>.yaml (a `timing:` block)."""
    import yaml

    name = _check_name(name)
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = Path(directory) / f"{name}.yaml"
    header = "# Draw Speed preset saved from the UI (task 4.1); timing part of a scene, docs/04 §7.1\n"
    body = yaml.safe_dump({"timing": timing.model_dump(mode="json")}, sort_keys=False, allow_unicode=True)
    path.write_text(header + body, encoding="utf-8")
    load_speed_preset(name, directory)  # round-trip check
    return path


def speed_controls(timing: TimingConfig) -> dict[str, object]:
    """UI values showing a timing: speed mode (segments table when it has one, else the timing as is),
    rows and the human pace switch."""
    if timing.speed_profile == "segments":
        mode = "segments"
    elif timing.mode == "realtime" and timing.speed_profile == "constant":
        mode = "seconds_per_line"
    else:
        mode = "preset"
    return {
        "mode": mode,
        "rows": [
            [None if s.portion is None else round(s.portion * 100, 4), s.seconds_per_line]
            for s in timing.segments
        ],  # fmt: skip
        "seconds_per_line": timing.realtime_seconds_per_line,
        "duration": timing.target_duration_s,
        "human_pace": timing.fatigue.active,
    }


# ------------------------------------------------------------------------------------- craftsman hand

NAIL_CHOICES = [
    ("Tự nhiên", "natural"),
    ("Hồng nude", "nude_pink"),
    ("Đỏ cổ điển", "classic_red"),
    ("French (đầu trắng)", "french"),
    ("Kim tuyến", "glitter"),
    ("Pastel (mỗi ngón một màu)", "pastel"),
    ("Màu tự chọn", "custom"),
]
BRACELET_CHOICES = [
    ("Không", "none"),
    ("Lắc bạc", "silver_chain"),
    ("Kiềng vàng", "gold_bangle"),
    ("Vòng ngọc trai", "pearl_beads"),
    ("Chỉ đỏ", "red_string"),
]
# hand anchors relative to the board (centre, diameter D) when a preset had no hand: as in the 9:16
# reference preset (shoulder +0.89 D right / +0.93 D down, spool +0.71 D / +1.16 D)
SHOULDER_REL = (0.89, 0.93)
SPOOL_REL = (0.71, 1.16)


@dataclass
class HandChoice:
    """Hand options of the UI (docs/04 §5.8)."""

    enabled: bool = True
    handedness: Literal["right", "left"] = "right"
    nails: str = "natural"
    nail_color: str | None = None
    bracelet: str = "none"
    ring: bool = False

    @classmethod
    def from_scene(cls, cfg: SceneConfig) -> HandChoice:
        """The choice a scene preset already makes."""
        h = cfg.hands
        s = h.style
        return cls(h.enabled, h.handedness, s.nails, s.nail_color, s.bracelet, s.ring)


@dataclass
class AudioChoice:
    """Soundtrack options of the UI (docs/04 §8.1): pin ticks on / off, background music file."""

    enabled: bool = False
    music: str | None = None
    music_gain_db: float | None = None

    @classmethod
    def from_scene(cls, cfg: SceneConfig) -> AudioChoice:
        """The choice a scene preset already makes."""
        a = cfg.audio
        return cls(a.enabled, str(a.music) if a.music else None, a.music_gain_db)


def apply_audio_choice(cfg: SceneConfig, audio: AudioChoice) -> SceneConfig:
    """Scene with the soundtrack options applied (music on its own turns the audio on)."""
    music = Path(audio.music) if audio.music else None
    update: dict[str, object] = {"enabled": bool(audio.enabled or music is not None), "music": music}
    if audio.music_gain_db is not None:
        update["music_gain_db"] = float(audio.music_gain_db)
    return cfg.model_copy(update={"audio": cfg.audio.model_copy(update=update)})


def _mirror_x(p: tuple[float, float], width: int) -> tuple[float, float]:
    return (float(width - p[0]), float(p[1]))


def apply_hand_choice(cfg: SceneConfig, hand: HandChoice) -> SceneConfig:
    """Scene with the hand options applied.

    - A preset without a hand (anchors never tuned) gets anchors derived from its board (SHOULDER_REL).
    - Left hand: anchors mirrored across the frame when the preset only defines the right side
      (the sprite set mirrors itself)."""
    h = cfg.hands
    update: dict[str, object] = {"enabled": bool(hand.enabled), "handedness": hand.handedness}
    color = hand.nail_color if hand.nails == "custom" else h.style.nail_color
    if hand.nails == "custom" and not color:
        raise ValueError("chọn màu nail cho kiểu 'Màu tự chọn'")
    update["style"] = h.style.model_copy(
        update={"nails": hand.nails, "nail_color": color, "bracelet": hand.bracelet, "ring": bool(hand.ring)}
    )
    anchors = dict(h.shoulder_anchors)
    spool = h.spool_anchor
    w = cfg.output.width
    cx, cy = cfg.board.center
    if hand.enabled and h.shoulder_anchors == HandsConfig().shoulder_anchors:  # never placed: from the board
        d = cfg.board.diameter_px
        right = (cx + SHOULDER_REL[0] * d, cy + SHOULDER_REL[1] * d)
        anchors = {"right": right, "left": _mirror_x(right, w)}
        spool = (cx + SPOOL_REL[0] * d, cy + SPOOL_REL[1] * d)
    if hand.handedness == "left":
        if "left" not in anchors:
            anchors["left"] = _mirror_x(anchors["right"], w)
        if spool[0] > cx:  # the free thread runs to the left hand's side
            spool = _mirror_x(spool, w)
    update["shoulder_anchors"] = anchors
    update["spool_anchor"] = spool
    return cfg.model_copy(update={"hands": h.model_copy(update=update)})


def hand_preview(cfg: SceneConfig, hand: HandChoice, height: int = 360) -> np.ndarray:
    """Look of the hand (pose 'pinch' with nails / bracelet / ring) on a light wood tone."""
    from PIL import Image

    from stringart.config import HandStyleConfig
    from stringart.render.hand import load_hand_set, style_pose

    sprites = load_hand_set(_repo_path(cfg.hands.sprites_dir) / cfg.hands.model)
    if hand.handedness == "left":
        sprites = sprites.left()
    style = HandStyleConfig(
        nails=hand.nails,
        nail_color=hand.nail_color if hand.nails == "custom" else None,
        bracelet=hand.bracelet,
        ring=bool(hand.ring),
    )
    pose = sprites.poses["pinch"]
    rgba = style_pose(pose, style).astype(np.float32) / 255.0  # premultiplied
    # keep the hand and the wrist (+ bracelet), not the whole forearm
    wx, wy = pose.wrist
    fx, fy = pose.fingertip
    reach = float(np.hypot(wx - fx, wy - fy))
    x0, x1 = min(fx, wx) - 0.75 * reach, max(fx, wx) + 0.75 * reach
    y0, y1 = min(fy, wy) - 0.25 * reach, max(fy, wy) + 0.45 * reach
    h, w = rgba.shape[:2]
    box = (slice(max(int(y0), 0), min(int(y1), h)), slice(max(int(x0), 0), min(int(x1), w)))
    rgba = rgba[box]
    a = rgba[..., 3:4]
    bg = np.array([0.87, 0.78, 0.62], np.float32)  # light oak
    rgb = rgba[..., :3] + bg * (1.0 - a)
    im = Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8))
    k = height / im.height
    return np.asarray(im.resize((max(round(im.width * k), 1), height), Image.LANCZOS))


def _number(v: object) -> float | None:
    """Table cell -> float (None for an empty cell)."""
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip().rstrip("%").replace(",", ".")
        if not v:
            return None
    f = float(v)  # type: ignore[arg-type]
    return None if f != f else f  # NaN (empty pandas cell)


def parse_segments(rows: list) -> list[dict]:
    """Table rows [% of the lines, seconds per line] -> timing.segments. An empty % on the last row
    means "the rest"; empty rows are skipped. Raises ValueError with a readable message."""
    out: list[dict] = []
    for i, row in enumerate(rows or [], start=1):
        cells = list(row) + [None, None]
        pct, spl = _number(cells[0]), _number(cells[1])
        if pct is None and spl is None:
            continue
        if spl is None or spl <= 0:
            raise ValueError(f"dòng {i}: số giây mỗi dây phải > 0")
        if pct is not None and not 0 < pct <= 100:
            raise ValueError(f"dòng {i}: % số dây phải trong (0, 100]")
        out.append({"portion": None if pct is None else pct / 100.0, "seconds_per_line": spl})
    if not out:
        raise ValueError("bảng tốc độ đang trống")
    if any(s["portion"] is None for s in out[:-1]):
        raise ValueError("chỉ dòng cuối được để trống % (nghĩa là phần còn lại)")
    total = sum(s["portion"] or 0.0 for s in out)
    if total > 1.0 + 1e-6:
        raise ValueError(f"tổng % số dây là {total * 100:g}% > 100%")
    return out


def segments_rows(cfg: SceneConfig) -> list[list]:
    """timing.segments -> table rows [% of the lines, seconds per line] (empty % = the rest)."""
    return [
        [None if s.portion is None else round(s.portion * 100, 4), s.seconds_per_line]
        for s in cfg.timing.segments
    ]


def _check_name(name: str) -> str:
    name = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", name):
        raise ValueError("tên preset chỉ gồm chữ không dấu, số, '_' hoặc '-' (tối đa 64 ký tự)")
    return name


def _in_temp_dir(path: Path) -> bool:
    import tempfile

    try:
        return Path(path).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
    except OSError:
        return False


def save_scene_preset(name: str, cfg: SceneConfig, directory: Path = SCENE_DIR) -> Path:
    """Write `cfg` as configs/scene/<name>.yaml (the built-in presets are protected).

    A background music file uploaded through the UI (a temp file) is not kept in the preset."""
    import yaml

    name = _check_name(name)
    if name in BUILTIN_SCENES:
        raise ValueError(f"'{name}' là preset có sẵn, hãy đặt tên khác")
    data = cfg.model_dump(mode="json", exclude_defaults=False)
    music = data["audio"].get("music")
    if music and _in_temp_dir(Path(music)):  # an upload (Gradio temp file) would vanish: not saved
        data["audio"]["music"] = None
    for section, key in (("background", "file"), ("pins", "label_font"), ("hands", "sprites_dir"),
                         ("overlay", "font"), ("audio", "tick_file"), ("audio", "music")):  # fmt: skip
        if data[section].get(key):
            data[section][key] = Path(data[section][key]).as_posix()  # portable YAML
    path = Path(directory) / f"{name}.yaml"
    header = "# Scene preset saved from the UI (task 4.1); see docs/04 §10\n"
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    load_scene_config(path)  # round-trip check
    return path


def estimate_duration(scene: SceneConfig, num_lines: int, parts: list[int] | None = None) -> float:
    """Video length (s) of `num_lines` lines under the scene timing; `parts` (lines of each colour
    part in stringing order, multicolor) adds the thread-change pauses."""
    from stringart.render.timeline import build_timeline

    changes = [] if not parts else [int(x) for x in np.cumsum(parts)[:-1]]
    return build_timeline(num_lines, scene.timing, scene.output.fps, changes).duration_s


def document_parts(doc) -> list[int] | None:  # noqa: ANN001
    """Lines of each colour part of a schema v2 document (None for v1)."""
    if not doc.is_multicolor:
        return None
    return [p.end - p.start for p in doc.parts()]


# ---------------------------------------------------------------------------------------------- crop


def manual_crop_box(width: int, height: int, cx: float, cy: float, size: float) -> tuple[int, int, int]:
    """Square crop from relative widgets: centre (cx, cy) in 0..1 of the image, side `size` in 0..1 of
    its shorter side; clamped inside the image."""
    side = int(round(float(np.clip(size, 0.05, 1.0)) * min(width, height)))
    side = max(min(side, width, height), 1)
    x = int(round(float(cx) * width - side / 2))
    y = int(round(float(cy) * height - side / 2))
    return (int(np.clip(x, 0, width - side)), int(np.clip(y, 0, height - side)), side)


def resolve_crop(
    rgb: np.ndarray,
    mode: CropMode,
    cx: float = 0.5,
    cy: float = 0.5,
    size: float = 1.0,
    face_scale: float = 2.6,
    alpha: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """The square crop the generator will use for `mode` (face: detected face, center: centred square).

    `alpha`: cutout mask of a background-removed PNG (`load_alpha`), as the generator uses it."""
    from stringart.generator.preprocess import face_crop_box, square_crop_box

    h, w = rgb.shape[:2]
    if mode == "manual":
        return manual_crop_box(w, h, cx, cy, size)
    if mode == "face":
        return tuple(int(v) for v in face_crop_box(rgb, face_scale, alpha))  # center fallback without a face
    return tuple(int(v) for v in square_crop_box(h, w, None))


def crop_overlay(rgb: np.ndarray, box: tuple[int, int, int], max_side: int = 640) -> np.ndarray:
    """Image dimmed outside the square crop, with the square and the board circle outlined."""
    import cv2

    x, y, s = box
    img = np.asarray(rgb, np.uint8)[..., :3].copy()
    k = min(1.0, max_side / max(img.shape[:2]))
    if k < 1.0:
        img = cv2.resize(
            img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA
        )
        x, y, s = round(x * k), round(y * k), max(round(s * k), 1)
    out = (img * 0.4).astype(np.uint8)
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    inside = (xx - (x + s / 2)) ** 2 + (yy - (y + s / 2)) ** 2 <= (s / 2) ** 2
    out[inside] = img[inside]
    lw = max(2, round(img.shape[1] / 300))
    cv2.rectangle(out, (x, y), (x + s - 1, y + s - 1), (255, 255, 255), lw)
    cv2.circle(out, (x + s // 2, y + s // 2), s // 2, (240, 200, 80), lw, lineType=cv2.LINE_AA)
    return out


def load_alpha(path: Path) -> np.ndarray | None:
    """Alpha of a background-removed PNG (float [0, 1]), None without transparency."""
    from stringart.generator.preprocess import load_alpha as _load_alpha

    return _load_alpha(Path(path))


def load_rgb(path: Path) -> np.ndarray:
    """Image file -> uint8 RGB (EXIF orientation applied), as the generator reads it."""
    from stringart.generator.preprocess import load_image

    return load_image(Path(path))


# ------------------------------------------------------------------------------------------ sessions


def session_dir(image: Path, root: Path = OUTPUT_ROOT) -> Path:
    """New output folder outputs/ui/<image stem>_<timestamp>."""
    stem = re.sub(r"[^\w\-]+", "_", Path(image).stem).strip("_") or "image"
    d = Path(root) / f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class GenerateUpdate:
    """One step of a generate job: live preview, progress (0..1), message; `output` when done."""

    preview: np.ndarray | None
    progress: float
    message: str
    output: object | None = None  # stringart.generator.GenerateOutput


def run_generate(
    image: Path,
    cfg: GeneratorConfig,
    out_dir: Path,
    crop: tuple[int, int, int] | None,
    snapshot_every: int = 250,
    preview_size: int = LIVE_PREVIEW_SIZE,
) -> Iterator[GenerateUpdate]:
    """Run the generator in a worker thread and yield live previews (shared darkness model) as the
    lines are chosen; the last update carries the GenerateOutput. Errors are re-raised."""
    from stringart.generator import generate_from_image
    from stringart.generator.export import render_preview
    from stringart.generator.greedy import contact_radius
    from stringart.generator.v2 import V2_PROGRESS_TOTAL

    events: queue.Queue = queue.Queue()
    result: dict[str, object] = {}

    def progress(done: int, total: int) -> None:
        events.put(("progress", done, total))

    def snapshot(seq: list[int]) -> None:
        events.put(("snapshot", seq))

    def work() -> None:
        try:
            result["out"] = generate_from_image(
                image, cfg, out_dir, None, crop, progress, snapshot, snapshot_every
            )
        except BaseException as err:  # noqa: BLE001 - re-raised in the caller's thread
            result["error"] = err
        finally:
            events.put(("done",))

    def draw(seq: list[int]) -> np.ndarray:
        return render_preview(
            seq, cfg.num_pins, cfg.board.pin_numbering, cfg.thread_opacity, cfg.resolution,
            cfg.thread.color, cfg.thread.background, preview_size, contact_radius(cfg),
        )  # fmt: skip

    if cfg.thread.colors:
        yield from _run_generate_color(image, cfg, out_dir, crop, events, result, work)
        return

    t0 = time.perf_counter()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    done_lines, last_seq = 0, None
    # share of the bar for the greedy lines; the v2 stage (refine / linear) fills the rest
    greedy_share = 0.0 if cfg.algorithm == "linear" else 0.5 if cfg.refine.after_greedy else 1.0
    yield GenerateUpdate(None, 0.0, "Đang tiền xử lý ảnh…")
    while True:
        ev = events.get()
        if ev[0] == "done":
            break
        if ev[0] == "progress":
            if ev[2] == V2_PROGRESS_TOTAL:  # v2 stage: phase progress, no partial sequence
                pct = min(ev[1] / ev[2], 1.0)
                what = "Tối ưu tuyến tính" if cfg.algorithm == "linear" else "Tinh chỉnh + nối lại một sợi"
                msg = f"{what}: {pct:.0%} ({time.perf_counter() - t0:.0f} s)"
                frac = greedy_share + (1.0 - greedy_share) * pct
                yield GenerateUpdate(None if last_seq is None else draw(last_seq), frac, msg)
            else:
                done_lines = ev[1]
            continue
        last_seq = ev[1]
        while not events.empty():  # skip stale snapshots when drawing is slower than the solver
            nxt = events.get()
            if nxt[0] == "done" or (nxt[0] == "progress" and nxt[2] == V2_PROGRESS_TOTAL):
                events.put(nxt)  # handled by the outer loop (keeps the event order for v2 stages)
                break
            if nxt[0] == "snapshot":
                last_seq = nxt[1]
            else:
                done_lines = nxt[1]
        n = len(last_seq) - 1
        msg = f"Đang tính: {n:,} / {cfg.max_lines:,} dây ({time.perf_counter() - t0:.0f} s)".replace(",", ".")
        frac = greedy_share * min(max(n, done_lines) / cfg.max_lines, 1.0)
        yield GenerateUpdate(draw(last_seq), frac, msg)
    worker.join()
    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    out = result["out"]
    s = out.document.stats  # type: ignore[attr-defined]
    msg = (
        f"Xong: {s.num_lines:,} dây trong {s.elapsed_s:.1f} s · SSIM {s.ssim:.3f} · "
        f"chỉ dài {s.thread_length_m:,.0f} m"
    ).replace(",", ".")
    preview = np.asarray(_read_png(out.paths.preview))  # type: ignore[attr-defined]
    yield GenerateUpdate(preview, 1.0, msg, out)


def _run_generate_color(
    image: Path,
    cfg: GeneratorConfig,
    out_dir: Path,
    crop: tuple[int, int, int] | None,
    events: queue.Queue,
    result: dict[str, object],
    work: Callable[[], None],
) -> Iterator[GenerateUpdate]:
    """Multicolor job: line-count progress (no partial preview), then the colour preview and dE00."""
    t0 = time.perf_counter()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    k = len(cfg.thread.colors)
    yield GenerateUpdate(None, 0.0, f"Đang tiền xử lý ảnh màu ({k} màu chỉ)…")
    while True:
        ev = events.get()
        if ev[0] == "done":
            break
        if ev[0] != "progress":
            continue
        while not events.empty():  # keep only the newest progress
            nxt = events.get()
            if nxt[0] == "done":
                events.put(nxt)
                break
            if nxt[0] == "progress":
                ev = nxt
        done, total = ev[1], max(ev[2], 1)
        msg = f"Đang tính {k} màu: {done:,} / {total:,} dây ({time.perf_counter() - t0:.0f} s)"
        yield GenerateUpdate(None, min(done / total, 1.0), msg.replace(",", "."))
    worker.join()
    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    out = result["out"]
    doc = out.document  # type: ignore[attr-defined]
    s, extra = doc.stats, doc.stats.model_extra or {}
    per = " / ".join(f"{t.name or t.color} {len(t.sequence) - 1:,}" for t in doc.threads or [])
    msg = (
        f"Xong: {s.num_lines:,} dây ({per}) trong {s.elapsed_s:.1f} s · "
        f"ΔE00 {extra.get('delta_e', 0):.1f} · SSIM L* {extra.get('ssim_l', 0):.3f} · "
        f"{len(doc.parts())} phần màu · chỉ dài {s.thread_length_m:,.0f} m"
    ).replace(",", ".")
    preview = np.asarray(_read_png(out.paths.preview))  # type: ignore[attr-defined]
    yield GenerateUpdate(preview, 1.0, msg, out)


def _read_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def run_render(
    sequence_json: Path,
    scene: SceneConfig,
    out_path: Path,
    progress: Callable[[int, int], None] | None = None,
):
    """Render the making-of video (same pipeline as `stringart render`); returns RenderOutput."""
    from stringart.render import render_video

    return render_video(Path(sequence_json), scene, Path(out_path), progress)
