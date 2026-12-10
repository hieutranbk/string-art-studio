from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, TimingConfig, load_scene_config
from stringart.render.hand import CLEAN_HOLD_S, MIN_WITHDRAW_S, HandRig, load_hand_set, offstage_point
from stringart.render.scene import scene_geometry
from stringart.render.timeline import build_timeline

ROOT = Path(__file__).resolve().parents[1]
HAND_PRESETS = ("topdown_wood_vertical", "topdown_wood_landscape", "horizontal_wood")


def _load(name: str):
    cfg = load_scene_config(ROOT / "configs" / "scene" / f"{name}.yaml")
    hands = cfg.hands.model_copy(update={"sprites_dir": ROOT / cfg.hands.sprites_dir})
    return cfg.model_copy(update={"hands": hands})


def _outside(p, w: int, h: int) -> bool:
    return not (0 <= p[0] < w and 0 <= p[1] < h)


@pytest.mark.parametrize("name", HAND_PRESETS)
def test_hand_preset_geometry(name: str) -> None:
    cfg = _load(name)
    w, h = cfg.output.width, cfg.output.height
    geo = scene_geometry(cfg, 200, PinNumbering())
    c, r = geo.center, geo.outer_radius
    assert r <= c[0] <= w - r and r <= c[1] <= h - r  # the board fits in the frame
    hands = cfg.hands
    assert hands.enabled and hands.model == "young_female"
    shoulder = hands.shoulder_anchors[hands.handedness]
    assert _outside(shoulder, w, h) and _outside(hands.spool_anchor, w, h)
    assert _outside(offstage_point(shoulder, geo), w, h)
    # the hand reaches every pin with a sensible arm (no pin closer than a hand width to the shoulder)
    rig = HandRig(hands, geo, (w, h), sprites=load_hand_set(ROOT / "assets/hands/young_female"))
    d = np.hypot(*(geo.pins_xy - np.asarray(shoulder)).T)
    hand_w = hands.scale * 2 * r
    assert d.min() > 2 * hand_w and d.max() < 2.2 * 2 * r
    assert rig.reach(hands.handedness, tuple(geo.pins_xy[int(d.argmax())])) == 1.0


@pytest.mark.parametrize("name", HAND_PRESETS)
def test_hand_preset_timing(name: str) -> None:
    cfg = _load(name)
    t = cfg.timing
    assert t.outro_s >= CLEAN_HOLD_S + MIN_WITHDRAW_S  # tie-off, leave, >= 2 s clean
    assert t.intro_s >= 1.5  # room for the knot close-up
    assert cfg.camera.intro_zoom > 1 and cfg.camera.intro_focus_first_pin
    assert t.speed_profile == "ramp" and t.ramp.cruise_slowdown < 1
    tl = build_timeline(4500, t, cfg.output.fps)
    assert tl.duration_s == pytest.approx(t.target_duration_s, abs=1 / cfg.output.fps)
    slow = tl.line_durations[: t.ramp.slow_lines]
    assert slow.mean() >= 0.2  # first lines slow enough to follow (uneven: human pace)
    assert t.fatigue.active and np.std(np.log(tl.line_durations)) > 0


def test_presets_use_distinct_styles() -> None:
    styles = {name: _load(name).hands.style for name in HAND_PRESETS}
    nails = {s.nails for s in styles.values()}
    bracelets = {s.bracelet for s in styles.values()}
    assert len(nails) == 3 and len(bracelets) == 3


def test_cruise_slowdown_front_loads_lines() -> None:
    base = TimingConfig(target_duration_s=24)
    eased = base.model_copy(update={"ramp": base.ramp.model_copy(update={"cruise_slowdown": 0.3})})
    a, b = build_timeline(4000, base, 30), build_timeline(4000, eased, 30)
    assert a.duration_s == b.duration_s and a.line_end[-1] == pytest.approx(b.line_end[-1])
    mid = a.intro_s + 0.5 * (a.draw_end_s - a.intro_s)
    assert np.searchsorted(b.line_end, mid) > 1.2 * np.searchsorted(a.line_end, mid)  # more lines early
    d = b.line_durations
    assert d[-6] > d[len(d) // 3]  # the cruise slows down towards the end
    assert np.all(np.isfinite(d)) and np.all(d > 0)


@pytest.mark.slow
@pytest.mark.parametrize("name", HAND_PRESETS)
def test_preset_preview_renders(name: str, tmp_path: Path) -> None:
    from PIL import Image
    from typer.testing import CliRunner

    from stringart.cli import app
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=200, resolution=128, min_distance=15, max_lines=300, recent_pins_window=5,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq_file = generate_from_image(img, cfg, tmp_path).paths.json
    out = tmp_path / f"{name}.mp4"
    r = CliRunner().invoke(
        app, ["render", str(seq_file), "--preset", name, "--preview", "-o", str(out), "-q"]
    )
    assert r.exit_code == 0, r.output
    thumb = np.asarray(Image.open(out.with_name(f"{name}.thumb.png")))
    assert thumb.shape[:2] == ((960, 540) if "vertical" in name else (540, 960))
