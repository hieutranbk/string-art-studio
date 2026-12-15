from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stringart.config import GeneratorConfig
from stringart.ui import logic


@pytest.fixture()
def blob(tmp_path: Path) -> Path:
    yy, xx = np.mgrid[0:90, 0:120]
    gray = (255 * np.clip(np.hypot(xx - 60, yy - 40) / 45, 0, 1)).astype(np.uint8)
    p = tmp_path / "my photo (1).png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(p)
    return p


def _small_cfg(**kw) -> GeneratorConfig:
    base = dict(num_pins=60, resolution=64, min_distance=5, max_lines=300, recent_pins_window=3,
                preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    return GeneratorConfig(**(base | kw))


def test_presets_are_listed() -> None:
    assert "portrait_200" in logic.generator_presets() and "default" in logic.generator_presets()
    assert {"topdown_wood_vertical", "minimal_bg"} <= set(logic.scene_presets())


def test_generator_config_applies_sliders() -> None:
    base = logic.generator_config("portrait_200")
    assert base.num_pins == 200 and base.max_lines == 4500
    cfg = logic.generator_config("portrait_200", 3000, 30, 20, 1.3, False)
    assert (cfg.max_lines, cfg.line_weight, cfg.min_distance) == (3000, 30, 20)
    assert cfg.preprocess.gamma == 1.3 and cfg.preprocess.clahe is False
    assert cfg.num_pins == 200  # untouched preset values
    with pytest.raises(Exception, match="line_weight"):
        logic.generator_config("portrait_200", line_weight=999)


def test_scene_config_speed_modes() -> None:
    preset = logic.scene_config("topdown_wood_vertical")
    assert preset.timing.mode == "target_duration" and preset.timing.speed_profile == "ramp"
    dur = logic.scene_config("topdown_wood_vertical", "duration", duration_s=60)
    assert dur.timing.mode == "target_duration" and dur.timing.target_duration_s == 60
    spl = logic.scene_config("topdown_wood_vertical", "seconds_per_line", seconds_per_line=0.2)
    assert spl.timing.mode == "realtime" and spl.timing.speed_profile == "constant"
    assert logic.estimate_duration(spl, 1000) == pytest.approx(0.2 * 1000 + 5, abs=0.1)
    assert logic.estimate_duration(dur, 4500) == pytest.approx(60, abs=0.05)
    off = logic.scene_config("topdown_wood_vertical", human_pace=False)
    assert not off.timing.fatigue.active and preset.timing.fatigue.active
    on = logic.scene_config("minimal_bg", human_pace=True)
    assert on.timing.fatigue.active
    with pytest.raises(ValueError):
        logic.scene_config("minimal_bg", "duration", duration_s=0)
    prev = logic.scene_config("topdown_wood_vertical", preview=True)
    assert (prev.output.width, prev.output.fps) == (540, 15)
    assert Path(prev.hands.sprites_dir).is_absolute() and Path(prev.hands.sprites_dir).is_dir()


def test_manual_crop_is_square_and_clamped() -> None:
    assert logic.manual_crop_box(400, 300, 0.5, 0.5, 1.0) == (50, 0, 300)
    assert logic.manual_crop_box(400, 300, 0.0, 0.0, 0.5) == (0, 0, 150)
    assert logic.manual_crop_box(400, 300, 1.0, 1.0, 0.5) == (250, 150, 150)
    x, y, s = logic.manual_crop_box(400, 300, 0.3, 0.7, 2.0)
    assert s == 300 and 0 <= x <= 100 and y == 0


def test_resolve_crop_and_overlay(blob: Path) -> None:
    rgb = logic.load_rgb(blob)
    assert logic.resolve_crop(rgb, "center") == (15, 0, 90)
    assert logic.resolve_crop(rgb, "manual", 0.5, 0.5, 0.5) == (38, 22, 45)
    x, y, s = logic.resolve_crop(rgb, "face")  # no face: centred fallback
    assert s <= 90 and x + s <= 120 and y + s <= 90
    img = logic.crop_overlay(rgb, (15, 0, 90))
    assert img.shape == (90, 120, 3) and img.dtype == np.uint8
    assert np.array_equal(img[45, 60], rgb[45, 60])  # inside the board circle: unchanged
    assert np.array_equal(img[45, 2], (rgb[45, 2] * 0.4).astype(np.uint8))  # outside: dimmed


def test_session_dir_is_sanitised(blob: Path, tmp_path: Path) -> None:
    d = logic.session_dir(blob, tmp_path / "ui")
    assert d.is_dir() and d.name.startswith("my_photo_1_")


def test_run_generate_streams_previews(blob: Path, tmp_path: Path) -> None:
    cfg = _small_cfg()
    ups = list(logic.run_generate(blob, cfg, tmp_path / "out", None, snapshot_every=50, preview_size=96))
    live = [u for u in ups if u.preview is not None and u.output is None]
    assert len(live) >= 2  # the preview grows while the solver runs
    prog = [u.progress for u in ups]
    assert prog == sorted(prog) and prog[-1] == 1.0
    assert live[0].preview.shape == (96, 96, 3)
    assert live[-1].preview.mean() < live[0].preview.mean()  # darker as lines are added
    out = ups[-1].output
    assert out is not None and out.paths.json.is_file() and out.paths.txt.is_file()
    assert "Xong" in ups[-1].message


def test_run_generate_reraises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(logic.run_generate(tmp_path / "missing.png", _small_cfg(), tmp_path, None))


def test_run_generate_linear_reports_phase_progress(blob: Path, tmp_path: Path) -> None:
    ups = list(logic.run_generate(blob, _small_cfg(algorithm="linear"), tmp_path, None))
    mid = [u for u in ups[1:-1]]
    assert mid and all("Tối ưu tuyến tính" in u.message for u in mid)
    assert [u.progress for u in mid] == sorted(u.progress for u in mid)
    assert ups[-1].output is not None and ups[-1].progress == 1.0


def test_greedy_snapshots_are_prefixes(blob: Path, tmp_path: Path) -> None:
    from stringart.generator import generate_from_image

    snaps: list[list[int]] = []
    cfg = _small_cfg(refine={"after_greedy": False})  # refine re-threads the lines: not a prefix any more
    out = generate_from_image(blob, cfg, tmp_path, snapshot=snaps.append, snapshot_every=40)
    final = list(out.document.indices())
    assert snaps and all(len(s) == 40 * (i + 1) + 1 for i, s in enumerate(snaps))
    assert all(final[: len(s)] == s for s in snaps if len(s) <= len(final))


def test_app_builds() -> None:
    pytest.importorskip("gradio")
    from stringart.ui.app import build_app

    app = build_app()
    assert app.title == "StringArt Studio"


@pytest.mark.slow
def test_ui_render_preview(blob: Path, tmp_path: Path) -> None:
    ups = list(logic.run_generate(blob, _small_cfg(), tmp_path, None))
    seq = ups[-1].output.paths.json
    scene = logic.scene_config("topdown_wood_vertical", "duration", duration_s=8, preview=True)
    res = logic.run_render(seq, scene, tmp_path / "v.mp4")
    assert res.video.is_file() and res.timeline.duration_s == pytest.approx(8, abs=0.1)


SEGMENTS = [[25, 0.1], [25, 0.05], [2, 1.0], [None, 0.01]]


def test_segments_timeline() -> None:
    from stringart.config import TimingConfig
    from stringart.render.timeline import build_timeline

    segs = logic.parse_segments(SEGMENTS)
    cfg = TimingConfig(mode="realtime", speed_profile="segments", segments=segs)
    tl = build_timeline(4000, cfg, 30)
    d = tl.line_durations
    assert (d[999], d[1000], d[1999], d[2000], d[2079], d[2080]) == (0.1, 0.05, 0.05, 1.0, 1.0, 0.01)
    assert tl.duration_s == pytest.approx(1000 * 0.1 + 1000 * 0.05 + 80 * 1.0 + 1920 * 0.01 + 5)
    fit = build_timeline(
        4000, cfg.model_copy(update={"mode": "target_duration", "target_duration_s": 60}), 30
    )
    assert fit.duration_s == pytest.approx(60, abs=0.05)
    assert fit.line_durations[2000] / fit.line_durations[0] == pytest.approx(10.0)  # relative speeds kept
    # portions below 100% without a "rest" row: the last segment runs to the end
    short = TimingConfig(
        mode="realtime", speed_profile="segments", segments=[{"portion": 0.5, "seconds_per_line": 0.2}]
    )
    assert np.all(build_timeline(100, short, 30).line_durations == 0.2)
    with pytest.raises(ValueError, match="needs at least one"):
        TimingConfig(speed_profile="segments")
    with pytest.raises(ValueError, match="> 1"):
        TimingConfig(speed_profile="segments", segments=[{"portion": 0.8, "seconds_per_line": 1}] * 2)


def test_parse_segments_messages() -> None:
    assert logic.parse_segments([["25%", "0,1"], ["", 0.01], [None, None]]) == [
        {"portion": 0.25, "seconds_per_line": 0.1},
        {"portion": None, "seconds_per_line": 0.01},
    ]
    assert logic.parse_segments([[float("nan"), 0.5]]) == [{"portion": None, "seconds_per_line": 0.5}]
    for rows, msg in (
        ([], "trống"),
        ([[50, 0]], "giây"),
        ([[150, 1]], "% số dây"),
        ([[None, 1], [50, 1]], "dòng cuối"),
        ([[60, 1], [60, 1]], "100%"),
    ):
        with pytest.raises(ValueError, match=msg):
            logic.parse_segments(rows)


def test_save_and_reload_segment_preset(tmp_path: Path) -> None:
    from stringart.config import load_scene_config

    cfg = logic.scene_config("topdown_wood_vertical", "segments", segments=SEGMENTS, absolute_paths=False)
    path = logic.save_scene_preset("my_speed", cfg, tmp_path)
    back = load_scene_config(path)
    assert back.timing.speed_profile == "segments"
    assert logic.segments_rows(back) == [[25.0, 0.1], [25.0, 0.05], [2.0, 1.0], [None, 0.01]]
    assert back.hands.sprites_dir.as_posix() == "assets/hands"  # portable relative path
    assert back == cfg
    for bad in ("topdown_wood_vertical", "a b", "", "x/y"):
        with pytest.raises(ValueError):
            logic.save_scene_preset(bad, cfg, tmp_path)


def test_crop_editor_values() -> None:
    import json

    from stringart.ui import crop_editor

    rgb = np.zeros((300, 2000, 3), np.uint8)
    msg = json.loads(crop_editor.image_value(rgb))
    assert msg["img"].startswith("data:image/jpeg;base64,")
    assert crop_editor.image_value(None) == ""
    assert crop_editor.parse_value("0.5,0.4,0.25") == (0.5, 0.4, 0.25)
    for bad in ("", None, '{"img": "x"}', "1,2", "0.5,0.5,0", "a,b,c"):
        assert crop_editor.parse_value(bad) is None
    js = crop_editor.editor_js()
    assert "FRAME_SHARE" not in js and "MAX_ZOOM" not in js and "watch('value'" in js
    assert "EDITOR_PX" not in crop_editor.html_template() + crop_editor.css_template()


def test_hand_choice_from_preset_and_applied() -> None:
    cfg = logic.scene_config("topdown_wood_vertical")
    h = logic.HandChoice.from_scene(cfg)
    assert (h.enabled, h.nails, h.bracelet, h.ring) == (True, "nude_pink", "silver_chain", True)
    red = logic.scene_config(
        "topdown_wood_vertical", hand=logic.HandChoice(nails="classic_red", bracelet="pearl_beads")
    )
    s = red.hands.style
    assert (s.nails, s.bracelet, s.ring) == ("classic_red", "pearl_beads", False)
    assert red.hands.shoulder_anchors == cfg.hands.shoulder_anchors  # tuned anchors kept
    off = logic.scene_config("topdown_wood_vertical", hand=logic.HandChoice(enabled=False))
    assert not off.hands.enabled
    with pytest.raises(ValueError, match="màu nail"):
        logic.scene_config("topdown_wood_vertical", hand=logic.HandChoice(nails="custom"))
    blue = logic.scene_config(
        "topdown_wood_vertical", hand=logic.HandChoice(nails="custom", nail_color="#3a6ee8")
    )
    assert blue.hands.style.nail_color == "#3a6ee8"


def test_left_hand_mirrors_the_anchors() -> None:
    cfg = logic.scene_config("topdown_wood_vertical", hand=logic.HandChoice(handedness="left"))
    w = cfg.output.width
    right = cfg.hands.shoulder_anchors["right"]
    assert cfg.hands.handedness == "left"
    assert cfg.hands.shoulder_anchors["left"] == (w - right[0], right[1])
    assert cfg.hands.spool_anchor[0] < cfg.board.center[0]  # the free thread goes to the left


def test_hand_on_a_preset_without_one() -> None:
    from stringart.config import PinNumbering
    from stringart.render.hand import offstage_point
    from stringart.render.scene import scene_geometry

    cfg = logic.scene_config("minimal_bg", hand=logic.HandChoice())
    assert cfg.hands.enabled
    w, h = cfg.output.width, cfg.output.height
    geo = scene_geometry(cfg, 200, PinNumbering())
    for side in ("right", "left"):
        p = cfg.hands.shoulder_anchors[side]
        assert not (0 <= p[0] < w and 0 <= p[1] < h)  # shoulder off-frame
        q = offstage_point(p, geo)
        assert not (0 <= q[0] < w and 0 <= q[1] < h)
    assert not (0 <= cfg.hands.spool_anchor[1] < h)


def test_hand_preview_and_saved_style(tmp_path: Path) -> None:
    from stringart.config import load_scene_config

    cfg = logic.scene_config("topdown_wood_vertical")
    a = logic.hand_preview(cfg, logic.HandChoice(nails="natural"), height=200)
    b = logic.hand_preview(
        cfg, logic.HandChoice(nails="classic_red", bracelet="gold_bangle", ring=True), height=200
    )
    assert a.shape[0] == 200 and a.shape[2] == 3 and a.shape == b.shape
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 0.5  # the style shows
    hand = logic.HandChoice(handedness="left", nails="french", bracelet="pearl_beads")
    saved = logic.save_scene_preset(
        "left_french", logic.scene_config("topdown_wood_vertical", absolute_paths=False, hand=hand), tmp_path
    )
    back = load_scene_config(saved)
    assert logic.HandChoice.from_scene(back) == logic.HandChoice(
        True, "left", "french", None, "pearl_beads", False
    )


def test_layouts_are_detected_and_applied() -> None:
    assert logic.layout_of(logic.scene_config("topdown_wood_vertical")) == "topdown_vertical"
    assert logic.layout_of(logic.scene_config("topdown_wood_landscape")) == "topdown_landscape"
    assert logic.layout_of(logic.scene_config("horizontal_wood")) == "horizontal"
    assert logic.layout_of(logic.scene_config("minimal_bg")) == "preset"
    base = logic.scene_config("topdown_wood_vertical")
    moved = logic.scene_config("topdown_wood_vertical", layout="horizontal")
    ref = logic.scene_config("horizontal_wood")
    assert (moved.output.width, moved.output.height) == (1920, 1080)
    assert (
        moved.board.center == ref.board.center and moved.hands.shoulder_anchors == ref.hands.shoulder_anchors
    )
    assert moved.hands.style == base.hands.style and moved.background == base.background  # other parts kept
    assert logic.scene_config("topdown_wood_vertical", layout="preset") == base
    with pytest.raises(ValueError, match="bố cục"):
        logic.scene_config("topdown_wood_vertical", layout="nope")


def test_background_choice() -> None:
    bg = logic.BackgroundChoice.from_scene(logic.scene_config("horizontal_wood"))
    assert (bg.kind, bg.wood_style, bg.grain) == ("texture", "walnut", "horizontal")
    wood = logic.scene_config("minimal_bg", background=logic.BackgroundChoice("texture", "teak", "vertical"))
    b = wood.background
    assert (b.type, b.wood_style, b.grain, b.file) == ("texture", "teak", "vertical", None)
    plain = logic.scene_config(
        "topdown_wood_vertical", background=logic.BackgroundChoice("solid", color="#223344")
    )
    assert (plain.background.type, plain.background.color) == ("solid", "#223344")
    img = logic.scene_preview(wood, width=240)
    assert img.shape[1] == 240 and abs(img.shape[0] - 135) <= 1 and img.dtype == np.uint8


def test_scene_preview_tilted() -> None:
    """Task 5.10: the 3/4 preset previews through its camera (same size, a different picture)."""
    tilted = logic.scene_config("tilted_wood_34")
    assert tilted.view.tilt_deg == 35.0
    flat = tilted.model_copy(update={"view": tilted.view.model_copy(update={"tilt_deg": 0.0})})
    a, b = logic.scene_preview(tilted, width=240), logic.scene_preview(flat, width=240)
    assert a.shape == b.shape
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 5
    assert "tilted_wood_34" in logic.scene_presets()


def test_speed_presets_roundtrip_and_reuse(tmp_path: Path) -> None:
    assert "tung_doan_vi_du" in logic.speed_presets()  # shipped example
    assert "speed" not in logic.scene_presets()  # the sub-folder is not a scene preset
    seg = logic.scene_config("topdown_wood_vertical", "segments", segments=SEGMENTS, human_pace=True).timing
    logic.save_speed_preset("mine", seg, tmp_path)
    assert logic.speed_presets(tmp_path) == ["mine"]
    back = logic.load_speed_preset("mine", tmp_path)
    assert back == seg
    ctl = logic.speed_controls(back)
    assert ctl["mode"] == "segments" and ctl["rows"][2] == [2.0, 1.0] and ctl["human_pace"]
    # reused with another scene: the timing comes from the Draw Speed preset
    other = logic.scene_config("horizontal_wood", timing_base=back.model_dump(mode="json"))
    assert other.timing == back and other.board.center == logic.scene_config("horizontal_wood").board.center
    # the speed widgets still refine it
    faster = logic.scene_config("horizontal_wood", "seconds_per_line", seconds_per_line=0.05,
                                timing_base=back.model_dump(mode="json"))  # fmt: skip
    assert faster.timing.speed_profile == "constant" and faster.timing.fatigue == back.fatigue
    ramp = logic.speed_controls(logic.scene_config("topdown_wood_vertical").timing)
    assert ramp["mode"] == "preset"
    spl = logic.speed_controls(
        logic.scene_config("minimal_bg", "seconds_per_line", seconds_per_line=0.3).timing
    )
    assert spl["mode"] == "seconds_per_line" and spl["seconds_per_line"] == 0.3
    with pytest.raises(ValueError):
        logic.save_speed_preset("bad name", seg, tmp_path)


def test_composed_scene_saves_every_part(tmp_path: Path) -> None:
    from stringart.config import load_scene_config

    cfg = logic.scene_config(
        "topdown_wood_vertical", "segments", segments=SEGMENTS, absolute_paths=False,
        layout="topdown_landscape", background=logic.BackgroundChoice("texture", "rustic_barn", "horizontal"),
        hand=logic.HandChoice(nails="glitter", bracelet="gold_bangle"),
    )  # fmt: skip
    back = load_scene_config(logic.save_scene_preset("combo", cfg, tmp_path))
    assert back == cfg
    assert back.output.width == 1920 and back.background.wood_style == "rustic_barn"
    assert back.hands.style.nails == "glitter" and back.timing.speed_profile == "segments"


def test_generator_config_cutout_background() -> None:
    preset = logic.generator_presets()[0]
    assert logic.generator_config(preset).preprocess.alpha_background == "light"
    for choice in ("dark", logic.CUTOUT_BACKGROUNDS["dark"]):
        assert logic.generator_config(preset, cutout_background=choice).preprocess.alpha_background == "dark"
    with pytest.raises(ValueError, match="cutout background"):
        logic.cutout_background_key("grey")


# ---------------------------------------------------------------- multicolor (task 5.17)


@pytest.fixture()
def color_png(tmp_path: Path) -> Path:
    """Disc subject: red top, skin middle, dark bottom; transparent background."""
    size = 128
    yy, xx = np.mgrid[:size, :size]
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = (232, 180, 143)
    rgba[yy < size // 3, :3] = (200, 16, 46)
    rgba[yy > 2 * size // 3, :3] = (30, 30, 30)
    rgba[..., 3] = np.where((xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (0.45 * size) ** 2, 255, 0)
    p = tmp_path / "colour.png"
    Image.fromarray(rgba).save(p)
    return p


def test_color_modes_and_presets() -> None:
    assert logic.color_mode_key(None) == "mono"
    assert logic.color_mode_key(logic.COLOR_MODES["auto"]) == "auto" == logic.color_mode_key("auto")
    with pytest.raises(ValueError):
        logic.color_mode_key("rainbow")
    assert "color_400" in logic.generator_presets()
    assert (
        logic.preset_color_mode("color_400") == "auto" and logic.preset_color_mode("portrait_200") == "mono"
    )
    names = [n for _, n in logic.thread_color_choices()]
    assert "black" in names and "skin" in names and "white" not in names
    cfg = logic.generator_config("color_400")
    assert cfg.thread.colors == [] and cfg.max_lines == 8000 and cfg.multicolor.parts == 2
    cfg = logic.generator_config("portrait_200", colors=["#000000", "#C8102E"])
    assert cfg.thread.colors == ["#000000", "#c8102e"]


def test_pick_palette_auto_and_manual(color_png: Path) -> None:
    cfg = _small_cfg(thread={"background": "#ffffff"})
    pal, target = logic.pick_palette(color_png, cfg, None, "auto", k=3)
    assert len(pal) == 3 and pal.colors[0] == "#000000" and target.color is not None
    sheet = logic.palette_sheet(target, pal, "#ffffff", side=100)
    assert sheet.shape == (140, 200, 3)
    assert "Palette 3 màu" in logic.palette_text(pal) and "ΔE00" in logic.palette_text(pal)
    man, _ = logic.pick_palette(color_png, cfg, None, logic.COLOR_MODES["manual"], names=["red", "skin"])
    assert man.names == ("black", "red", "skin")  # black is always there
    with pytest.raises(ValueError, match="ít nhất"):
        logic.pick_palette(color_png, cfg, None, "manual", names=[])
    with pytest.raises(ValueError, match="multicolor"):
        logic.pick_palette(color_png, cfg, None, "mono")
    with pytest.raises(ValueError, match="light"):
        logic.pick_palette(color_png, _small_cfg(thread={"background": "#202020"}), None, "auto")


def test_run_generate_multicolor_and_estimate(color_png: Path, tmp_path: Path) -> None:
    colors = ["#000000", "#c8102e", "#e8b48f"]
    cfg = _small_cfg(
        thread={"background": "#ffffff", "colors": colors}, multicolor={"parts": 2, "min_part_lines": 20}
    )
    ups = list(logic.run_generate(color_png, cfg, tmp_path / "out", None))
    prog = [u.progress for u in ups]
    assert prog == sorted(prog) and prog[-1] == 1.0
    assert any("Đang tính 3 màu" in u.message for u in ups[1:-1])
    last = ups[-1]
    assert "ΔE00" in last.message and "phần màu" in last.message and last.preview.ndim == 3
    doc = last.output.document
    assert doc.is_multicolor and logic.document_parts(doc) == [p.end - p.start for p in doc.parts()]
    scene = logic.scene_config("topdown_wood_vertical", "duration", duration_s=60)
    parts = logic.document_parts(doc)
    assert logic.estimate_duration(scene, doc.stats.num_lines, parts) == pytest.approx(60, abs=0.1)
    scene = logic.scene_config("topdown_wood_vertical", "seconds_per_line", seconds_per_line=0.05)
    mono = logic.estimate_duration(scene, doc.stats.num_lines)
    color = logic.estimate_duration(scene, doc.stats.num_lines, parts)
    assert color == pytest.approx(mono + (len(parts) - 1) * scene.timing.color_change_s, abs=0.15)


@pytest.mark.slow
def test_ui_color_render_preview(color_png: Path, tmp_path: Path) -> None:
    colors = ["#000000", "#c8102e", "#e8b48f"]
    cfg = _small_cfg(thread={"background": "#ffffff", "colors": colors}, multicolor={"parts": 1})
    out = list(logic.run_generate(color_png, cfg, tmp_path, None))[-1].output
    scene = logic.scene_config("topdown_wood_vertical", "duration", duration_s=20, preview=True)
    res = logic.run_render(out.paths.json, scene, tmp_path / "v.mp4")
    n_changes = len(out.document.parts()) - 1  # colours without lines are left out of the file
    assert n_changes >= 1 and res.video.is_file()
    assert len([h for h in res.timeline.holds if h.kind == "change"]) == n_changes
