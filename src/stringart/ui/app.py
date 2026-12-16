"""Gradio UI (docs/05 task 4.1): upload -> square crop -> generate (live preview) -> render -> download.

Run with `python -m stringart ui`. The logic lives in `ui/logic.py`; this module only builds widgets.
"""

from __future__ import annotations

from pathlib import Path

from stringart.config import MAX_PINS
from stringart.ui import crop_editor, logic

CROP_CHOICES = [("Tự động theo khuôn mặt", "face"), ("Giữa ảnh", "center"), ("Thủ công", "manual")]
SPEED_CHOICES = [
    ("Giữ nguyên theo preset (cảnh hoặc Draw Speed)", "preset"),
    ("Tổng thời lượng video", "duration"),
    ("Tốc độ đều: giây mỗi dây", "seconds_per_line"),
    ("Theo từng đoạn (% số dây)", "segments"),
]
SEGMENT_HEADERS = ["% số dây (trống = phần còn lại)", "Giây mỗi dây"]
DEFAULT_GENERATOR = "portrait_200"
DEFAULT_MANUAL_COLORS = ["black", "dark_brown", "red", "skin"]
DEFAULT_SCENE = "topdown_wood_vertical"


def _pick(options: list[str], wanted: str) -> str | None:
    return wanted if wanted in options else (options[0] if options else None)


def build_app():  # -> gr.Blocks
    """Build the Gradio app (not launched)."""
    import gradio as gr

    gen_presets, scenes = logic.generator_presets(), logic.scene_presets()
    gen0 = logic.generator_config(_pick(gen_presets, DEFAULT_GENERATOR))

    # ------------------------------------------------------------------ callbacks

    def on_preset(preset: str):
        cfg = logic.generator_config(preset)
        return (
            gr.update(value=logic.COLOR_MODES[logic.preset_color_mode(preset)]),
            gr.update(value=cfg.num_pins),
            gr.update(value=cfg.board.diameter_mm),
            logic.pin_info(cfg.num_pins, cfg.board.diameter_mm, cfg.board.pin_diameter_mm),
            gr.update(value=cfg.max_lines),
            gr.update(value=cfg.line_weight),
            gr.update(value=cfg.min_distance),
            gr.update(value=cfg.preprocess.gamma),
            gr.update(value=cfg.preprocess.clahe),
        )

    def on_pins(n: int, diameter: float):
        """User changed the pin count: lines / weight / spacing follow the recommendation."""
        rec = logic.recommended_generator_params(int(n))
        return (
            gr.update(value=rec["max_lines"]),
            gr.update(value=rec["line_weight"]),
            gr.update(value=rec["min_distance"], maximum=max(int(n) // 2, 2)),
            logic.pin_info(int(n), float(diameter or 500)),
        )

    def on_diameter(n: int, diameter: float):
        return logic.pin_info(int(n), float(diameter or 500))

    def crop_preview(image: str | None, mode: str):
        """Auto modes: image with the crop outlined; manual mode: the interactive editor instead."""
        if mode == "manual":
            return gr.update(visible=False), gr.update(visible=True)
        if not image:
            return gr.update(visible=True, value=None), gr.update(visible=False)
        rgb = logic.load_rgb(Path(image))
        view = logic.crop_overlay(rgb, logic.resolve_crop(rgb, mode, alpha=logic.load_alpha(Path(image))))
        return gr.update(visible=True, value=view), gr.update(visible=False)

    def on_image(image: str | None, mode: str):
        view, editor_vis = crop_preview(image, mode)
        value = crop_editor.image_value(logic.load_rgb(Path(image)) if image else None)
        return view, gr.update(value=value, visible=mode == "manual"), None

    def on_editor(value: str):
        return crop_editor.parse_value(value)

    def resolve(rgb, mode: str, frac, face_scale: float = 2.6, alpha=None):
        if mode == "manual" and frac is not None:
            return logic.resolve_crop(rgb, "manual", *frac)
        mode = "center" if mode == "manual" else mode
        return logic.resolve_crop(rgb, mode, face_scale=face_scale, alpha=alpha)

    def gen_config(
        preset, pins, diameter, max_lines, weight, min_dist, gamma, clahe, algo, cutout_bg, colors
    ):
        try:
            return logic.generator_config(
                preset, max_lines, weight, min_dist, gamma, clahe, num_pins=pins, diameter_mm=diameter,
                algorithm=algo, cutout_background=cutout_bg, colors=colors,
            )  # fmt: skip
        except Exception as err:
            raise gr.Error(f"Cấu hình không hợp lệ: {err}") from err

    def palette_key(image, mode, frac, cmode, n_colors, picks) -> list:
        return [
            str(image),
            mode,
            list(frac or []),
            logic.color_mode_key(cmode),
            int(n_colors),
            sorted(picks or []),
        ]

    def compute_palette(image, mode, frac, gen_vals, cmode, n_colors, picks):
        """(palette, target, crop) for the current widgets."""
        cfg = gen_config(*gen_vals, [])
        rgb = logic.load_rgb(Path(image))
        crop = resolve(rgb, mode, frac, cfg.preprocess.face_crop_scale, logic.load_alpha(Path(image)))
        try:
            pal, target = logic.pick_palette(Path(image), cfg, crop, cmode, int(n_colors), picks)
        except ValueError as err:
            raise gr.Error(f"Không chọn được palette: {err}") from err
        return pal, target, cfg

    def on_palette(image, mode, frac, *vals):
        if not image:
            raise gr.Error("Hãy tải ảnh lên trước.")
        gen_vals, (cmode, n_colors, picks) = vals[:10], vals[10:13]
        if logic.color_mode_key(cmode) == "mono":
            return gr.update(visible=False), "", None
        pal, target, cfg = compute_palette(image, mode, frac, gen_vals, cmode, n_colors, picks)
        sheet = logic.palette_sheet(target, pal, cfg.thread.background)
        state = {"key": palette_key(image, mode, frac, cmode, n_colors, picks), "colors": list(pal.colors)}
        return gr.update(value=sheet, visible=True), logic.palette_text(pal), state

    def on_color_mode(cmode):
        key = logic.color_mode_key(cmode)
        return (
            gr.update(visible=key == "auto"),
            gr.update(visible=key == "manual"),
            gr.update(visible=key != "mono"),
            gr.update(visible=False),
        )

    def on_generate(
        image,
        mode,
        frac,
        preset,
        pins,
        diameter,
        max_lines,
        weight,
        min_dist,
        gamma,
        clahe,
        algo,
        cutout_bg,
        cmode,
        n_colors,
        picks,
        pal_state,
        progress=gr.Progress(),
    ):
        if not image:
            raise gr.Error("Hãy tải ảnh lên trước.")
        gen_vals = (preset, pins, diameter, max_lines, weight, min_dist, gamma, clahe, algo, cutout_bg)
        colors: list[str] = []
        if logic.color_mode_key(cmode) != "mono":
            key = palette_key(image, mode, frac, cmode, n_colors, picks)
            if pal_state and pal_state.get("key") == key:  # palette already previewed for these widgets
                colors = list(pal_state["colors"])
            else:
                progress(0.0, desc="Đang chọn palette")
                colors = list(compute_palette(image, mode, frac, gen_vals, cmode, n_colors, picks)[0].colors)
        cfg = gen_config(*gen_vals, colors)
        rgb = logic.load_rgb(Path(image))
        crop = resolve(rgb, mode, frac, cfg.preprocess.face_crop_scale, logic.load_alpha(Path(image)))
        out_dir = logic.session_dir(Path(image))
        progress(0.0, desc="Bắt đầu")
        for up in logic.run_generate(Path(image), cfg, out_dir, crop):
            progress(up.progress, desc=up.message)
            if up.output is None:
                yield up.preview, up.message, gr.update(), None
            else:
                p = up.output.paths
                files = [str(p.json), str(p.txt), str(p.guide), str(p.preview), str(p.compare)]
                yield up.preview, up.message, files, str(p.json)

    # ------------------------------------------------------------------ step 3: scene parts

    def hand_choice(on, side, nails, color, bracelet, ring) -> logic.HandChoice:
        return logic.HandChoice(bool(on), side or "right", nails or "natural", color or None,
                                bracelet or "none", bool(ring))  # fmt: skip

    def bg_choice(kind, wood, grain, color) -> logic.BackgroundChoice:
        return logic.BackgroundChoice(kind or "texture", wood or "light_oak", grain or "vertical",
                                      color or "#ebe7df")  # fmt: skip

    def compose(vals: tuple, preview: bool = False, absolute: bool = True):
        """Scene assembled from the step-3 widgets (STEP3 order)."""
        (scene, layout, kind, wood, grain, bg_color, on, side, nails, color, bracelet, ring,
         speed, duration, spl, table, pace, base, sound, music, music_db) = vals  # fmt: skip
        return logic.scene_config(
            scene,
            speed,
            duration,
            spl,
            pace,
            preview=preview,
            segments=table,
            absolute_paths=absolute,
            hand=hand_choice(on, side, nails, color, bracelet, ring),
            layout=layout,
            background=bg_choice(kind, wood, grain, bg_color),
            timing_base=base,
            audio=logic.AudioChoice(bool(sound), music or None, music_db),
        )

    def on_scene(scene: str):
        """Loading a scene preset fills every part: layout, background, hand, Draw Speed."""
        try:
            cfg = logic.scene_config(scene, absolute_paths=False)
        except Exception as err:
            raise gr.Error(f"Preset lỗi: {err}") from err
        bg, h, sp = logic.BackgroundChoice.from_scene(cfg), logic.HandChoice.from_scene(cfg), cfg.timing
        au = logic.AudioChoice.from_scene(cfg)
        ctl = logic.speed_controls(sp)
        return (
            gr.update(value=logic.layout_of(cfg)),
            gr.update(value=bg.kind),
            gr.update(value=bg.wood_style),
            gr.update(value=bg.grain),
            gr.update(value=bg.color),
            gr.update(value=h.enabled),
            gr.update(value=h.handedness),
            gr.update(value=h.nails),
            gr.update(value=h.nail_color or "#c0392b"),
            gr.update(value=h.bracelet),
            gr.update(value=h.ring),
            gr.update(value=ctl["mode"]),
            gr.update(value=ctl["duration"]),
            gr.update(value=ctl["seconds_per_line"]),
            gr.update(value=ctl["rows"] or logic.DEFAULT_SEGMENTS),
            gr.update(value=ctl["human_pace"]),
            None,  # timing_base: the scene's own timing
            gr.update(value=au.enabled),
            gr.update(value=au.music),
            gr.update(value=au.music_gain_db),
            gr.update(value=None),  # speed preset picker
        )

    def on_look(*vals):
        """Any layout / background / hand change: refresh the scene and hand previews."""
        try:
            cfg = compose(vals)
        except Exception as err:
            raise gr.Error(f"Cấu hình không hợp lệ: {err}") from err
        (_, _, kind, _, _, _, on, side, nails, color, bracelet, ring) = vals[:12]
        hand_img = (
            logic.hand_preview(cfg, hand_choice(on, side, nails, color, bracelet, ring)) if on else None
        )
        return (
            logic.scene_preview(cfg),
            gr.update(value=hand_img, visible=bool(on)),
            gr.update(visible=nails == "custom"),
            gr.update(visible=kind == "texture"),
            gr.update(visible=kind == "texture"),
            gr.update(visible=kind == "solid"),
        )

    def on_speed_pick(name: str | None):
        """A Draw Speed preset replaces the timing (whatever the scene preset)."""
        if not name:
            return (gr.update(),) * 5 + (gr.update(),)
        try:
            timing = logic.load_speed_preset(name)
        except Exception as err:
            raise gr.Error(f"Preset Draw Speed lỗi: {err}") from err
        ctl = logic.speed_controls(timing)
        return (
            gr.update(value=ctl["mode"]),
            gr.update(value=ctl["duration"]),
            gr.update(value=ctl["seconds_per_line"]),
            gr.update(value=ctl["rows"] or logic.DEFAULT_SEGMENTS),
            gr.update(value=ctl["human_pace"]),
            timing.model_dump(mode="json"),
        )

    def on_save_speed(name, *vals):
        try:
            timing = compose(vals, absolute=False).timing
            path = logic.save_speed_preset(name, timing)
        except Exception as err:
            raise gr.Error(f"Không lưu được preset Draw Speed: {err}") from err
        return (
            gr.update(choices=logic.speed_presets(), value=path.stem),
            f"Đã lưu Draw Speed `{path.stem}` vào `configs/scene/speed`.",
        )

    def on_estimate(seq_json, *vals):
        from stringart.generator.export import load_sequence_file

        try:
            cfg = compose(vals)
        except Exception as err:
            return f"Cấu hình không hợp lệ: {err}"
        if not seq_json:
            return "Chưa có thứ tự nối đinh: bấm **Sinh thứ tự** trước để ước tính độ dài video."
        doc = load_sequence_file(Path(seq_json))
        n = doc.stats.num_lines
        secs = logic.estimate_duration(cfg, n, logic.document_parts(doc))
        m, s = divmod(round(secs), 60)
        return f"{n:,} dây → video dài khoảng **{m} phút {s} giây** ({secs:.0f} s).".replace(",", ".")

    def on_save_scene(name, *vals):
        try:
            path = logic.save_scene_preset(name, compose(vals, absolute=False))
        except Exception as err:
            raise gr.Error(f"Không lưu được preset cảnh: {err}") from err
        return (
            gr.update(choices=logic.scene_presets(), value=path.stem),
            f"Đã lưu preset cảnh `{path.stem}` vào `configs/scene`.",
        )

    def on_render(seq_json, vals: tuple, preview: bool, progress):
        if not seq_json:
            raise gr.Error("Chưa có thứ tự nối đinh: bấm Sinh thứ tự trước.")
        try:
            cfg = compose(vals, preview=preview)
        except Exception as err:
            raise gr.Error(f"Cấu hình không hợp lệ: {err}") from err
        seq = Path(seq_json)
        stem = seq.name.removesuffix(".stringart.json")
        out = seq.with_name(f"{stem}.{vals[0]}{'.preview' if preview else ''}.mp4")

        def cb(done: int, total: int) -> None:
            progress(done / max(total, 1), desc=f"Render frame {done} / {total}")

        try:
            res = logic.run_render(seq, cfg, out, cb)
        except Exception as err:
            raise gr.Error(f"Render lỗi: {err}") from err
        tl = res.timeline
        msg = (
            f"Xong: {tl.n_frames} frame {res.width}×{res.height}, {tl.duration_s:.1f} s video, "
            f"render {res.elapsed_s:.0f} s ({res.render_fps:.0f} fps)."
        )
        files = [str(seq), str(seq.with_name(f"{stem}.sequence.txt"))]
        guide = seq.with_name(f"{stem}.guide.pdf")
        files += [str(guide)] if guide.is_file() else []
        files.append(str(res.video))
        return str(res.video), msg, files

    # ------------------------------------------------------------------ layout

    scene0 = _pick(scenes, DEFAULT_SCENE)
    cfg0 = logic.scene_config(scene0)
    bg0, h0 = logic.BackgroundChoice.from_scene(cfg0), logic.HandChoice.from_scene(cfg0)
    ctl0 = logic.speed_controls(cfg0.timing)

    with gr.Blocks(title="StringArt Studio") as app:
        gr.Markdown(
            "# StringArt Studio\n"
            "Biến ảnh chân dung thành tranh chỉ quấn đinh trên khung tròn, kèm video mô phỏng người thợ đan. "
            "Chỉ dùng ảnh bạn có quyền sử dụng."
        )
        seq_state = gr.State(None)
        with gr.Row():
            with gr.Column():
                gr.Markdown("## 1. Ảnh và khung crop")
                # image_mode=None: the file as uploaded (RGB conversion drops a PNG cutout's alpha)
                image = gr.Image(
                    type="filepath", image_mode=None, label="Ảnh gốc", sources=["upload", "clipboard"]
                )
                crop_mode = gr.Radio(CROP_CHOICES, value="face", label="Crop vuông")
                crop_view = gr.Image(label="Vùng sẽ đan (sáng)", interactive=False)
                editor = gr.HTML(
                    "",
                    html_template=crop_editor.html_template(),
                    css_template=crop_editor.css_template(),
                    js_on_load=crop_editor.editor_js(),
                    visible=False,
                    elem_id="crop-editor",
                )
                crop_frac = gr.State(None)  # manual crop (cx, cy, size) from the editor
            with gr.Column():
                gr.Markdown("## 2. Sinh thứ tự nối đinh")
                gen_preset = gr.Dropdown(
                    gen_presets, value=_pick(gen_presets, DEFAULT_GENERATOR), label="Preset số đinh"
                )
                with gr.Row():
                    pins = gr.Slider(
                        60, MAX_PINS, gen0.num_pins, step=10, label="Số đinh", elem_id="num-pins", scale=3
                    )
                    diameter = gr.Number(
                        gen0.board.diameter_mm,
                        label="Đường kính khung (mm)",
                        minimum=100,
                        maximum=3000,
                        scale=1,
                    )
                pin_note = gr.Markdown(
                    logic.pin_info(gen0.num_pins, gen0.board.diameter_mm, gen0.board.pin_diameter_mm)
                )
                max_lines = gr.Slider(200, 12000, gen0.max_lines, step=100, label="Số dây tối đa")
                line_weight = gr.Slider(
                    5, 150, gen0.line_weight, step=1, label="Độ đậm một dây (line weight)"
                )
                min_dist = gr.Slider(
                    1,
                    max(gen0.num_pins // 2, 2),
                    gen0.min_distance,
                    step=1,
                    label="Khoảng cách đinh tối thiểu (số đinh bỏ qua hai bên)",
                )
                gamma = gr.Slider(
                    0.5, 2.0, gen0.preprocess.gamma, step=0.05, label="Tương phản (gamma: > 1 tối hơn)"
                )
                clahe = gr.Checkbox(gen0.preprocess.clahe, label="Tăng tương phản cục bộ (CLAHE)")
                cutout_bg = gr.Radio(
                    list(logic.CUTOUT_BACKGROUNDS.values()),
                    value=logic.CUTOUT_BACKGROUNDS[gen0.preprocess.alpha_background],
                    label="Nền đã tách (PNG nền trong suốt)",
                    info="Sáng: chi tiết bóng đổ tốt hơn; Tối: tóc / da sáng nổi khối hơn. Ảnh khác bỏ qua",
                )
                algo = gr.Radio(
                    list(logic.ALGORITHMS.values()),
                    value=logic.algorithm_choice(gen0),
                    label="Thuật toán",
                    info="v2: giải bình phương tối thiểu + tinh chỉnh + nối thành một sợi (docs/09 §A). "
                    "Nhiều màu luôn dùng greedy màu",
                )
                mode0 = logic.preset_color_mode(_pick(gen_presets, DEFAULT_GENERATOR) or "")
                with gr.Accordion("Chỉ màu", open=True):
                    color_mode = gr.Radio(
                        list(logic.COLOR_MODES.values()), value=logic.COLOR_MODES[mode0], label="Màu chỉ",
                        info="Nhiều màu cần mặt khung sáng; ảnh PNG đã tách nền cho màu tốt nhất. "
                        "Preset color_* đã chỉnh cho ảnh màu", elem_id="color-mode",
                    )  # fmt: skip
                    n_colors = gr.Slider(
                        2, 6, 4, step=1, label="Số màu chỉ (gồm đen)", visible=mode0 == "auto",
                        elem_id="n-colors",
                    )  # fmt: skip
                    color_pick = gr.CheckboxGroup(
                        logic.thread_color_choices(), value=DEFAULT_MANUAL_COLORS,
                        label="Màu chỉ (đen luôn có)", visible=False, elem_id="color-pick",
                    )  # fmt: skip
                    pal_btn = gr.Button("Xem trước palette", visible=mode0 != "mono", elem_id="palette-btn")
                    pal_view = gr.Image(
                        label="Mục tiêu màu | dithering vào palette", interactive=False, visible=False,
                        elem_id="palette-view",
                    )  # fmt: skip
                    pal_note = gr.Markdown()
                pal_state = gr.State(None)  # {"key": widget values, "colors": ['#rrggbb', ...]}
                gen_btn = gr.Button("Sinh thứ tự", variant="primary")
                live = gr.Image(label="Preview (cập nhật dần)", interactive=False)
                gen_status = gr.Markdown()
                gen_files = gr.File(
                    label="Tải về: JSON, TXT, hướng dẫn PDF, ảnh preview", file_count="multiple"
                )
            with gr.Column():
                gr.Markdown("## 3. Video mô phỏng")
                gr.Markdown(
                    "*Preset cảnh là bộ cấu hình của bước này: bố cục, nền bàn, bàn tay, Draw Speed. "
                    "Chọn preset để nạp, chỉnh từng phần (ghép tuỳ ý), rồi lưu thành preset mới.*"
                )
                scene = gr.Dropdown(scenes, value=scene0, label="Preset cảnh", elem_id="scene-preset")
                with gr.Accordion("Bố cục và nền bàn", open=True):
                    layout = gr.Radio(
                        logic.LAYOUT_CHOICES, value=logic.layout_of(cfg0), label="Bố cục khung hình",
                        elem_id="layout",
                    )  # fmt: skip
                    bg_kind = gr.Radio(
                        [("Bàn gỗ", "texture"), ("Màu trơn", "solid")], value=bg0.kind, label="Nền bàn",
                        elem_id="bg-kind",
                    )  # fmt: skip
                    with gr.Row():
                        wood = gr.Dropdown(
                            logic.WOOD_CHOICES, value=bg0.wood_style, label="Loại gỗ",
                            visible=bg0.kind == "texture", elem_id="wood",
                        )  # fmt: skip
                        grain = gr.Radio(
                            [("Vân dọc", "vertical"), ("Vân ngang", "horizontal")], value=bg0.grain,
                            label="Hướng vân", visible=bg0.kind == "texture",
                        )  # fmt: skip
                    bg_color = gr.ColorPicker(bg0.color, label="Màu nền", visible=bg0.kind == "solid")
                    look = gr.Image(
                        logic.scene_preview(cfg0), label="Xem trước bố cục và nền", interactive=False,
                        elem_id="scene-look",
                    )  # fmt: skip
                with gr.Accordion("Bàn tay người thợ", open=True):
                    with gr.Row():
                        hand_on = gr.Checkbox(h0.enabled, label="Hiện bàn tay đi chỉ", elem_id="hand-on")
                        handed = gr.Radio(
                            [("Tay phải", "right"), ("Tay trái", "left")],
                            value=h0.handedness,
                            label="Tay thuận",
                        )
                    with gr.Row():
                        nails = gr.Dropdown(
                            logic.NAIL_CHOICES, value=h0.nails, label="Sơn móng (nail)", elem_id="hand-nails"
                        )
                        nail_color = gr.ColorPicker(
                            h0.nail_color or "#c0392b", label="Màu nail", visible=h0.nails == "custom"
                        )
                    with gr.Row():
                        bracelet = gr.Dropdown(
                            logic.BRACELET_CHOICES,
                            value=h0.bracelet,
                            label="Vòng tay",
                            elem_id="hand-bracelet",
                        )
                        ring = gr.Checkbox(h0.ring, label="Đeo nhẫn")
                    hand_img = gr.Image(
                        logic.hand_preview(cfg0, h0) if h0.enabled else None,
                        label="Xem trước bàn tay",
                        interactive=False,
                        height=260,
                        visible=h0.enabled,
                        elem_id="hand-preview",
                    )
                with gr.Accordion("Draw Speed", open=True):
                    speed_pick = gr.Dropdown(
                        logic.speed_presets(), value=None, label="Preset Draw Speed (dùng lại cho mọi cảnh)",
                        elem_id="speed-pick",
                    )  # fmt: skip
                    speed = gr.Radio(
                        SPEED_CHOICES, value=ctl0["mode"], label="Cách chạy", elem_id="speed-mode"
                    )
                    duration = gr.Slider(
                        10, 1800, ctl0["duration"], step=1, label="Tổng thời lượng (giây)",
                        visible=ctl0["mode"] == "duration",
                    )  # fmt: skip
                    spl = gr.Slider(
                        0.02, 3.0, ctl0["seconds_per_line"], step=0.01, label="Giây mỗi dây",
                        visible=ctl0["mode"] == "seconds_per_line",
                    )  # fmt: skip
                    table = gr.Dataframe(
                        value=ctl0["rows"] or logic.DEFAULT_SEGMENTS,
                        headers=SEGMENT_HEADERS,
                        datatype=["number", "number"],
                        type="array",
                        row_count=(4, "dynamic"),
                        column_count=(2, "fixed"),
                        label="Tốc độ theo từng đoạn (theo thứ tự; % tính trên tổng số dây)",
                        interactive=True,
                        visible=ctl0["mode"] == "segments",
                        elem_id="speed-table",
                    )
                    pace = gr.Checkbox(
                        ctl0["human_pace"], label="Nhịp người thật (lúc nhanh lúc chậm, mỏi tay, nghỉ tay)"
                    )
                    with gr.Row():
                        speed_name = gr.Textbox(
                            label="Lưu Draw Speed thành preset", placeholder="vd: tang_dan_toc_do",
                            elem_id="speed-name",
                        )  # fmt: skip
                        save_speed_btn = gr.Button("Lưu Draw Speed", elem_id="save-speed")
                    speed_status = gr.Markdown()
                timing_base = gr.State(None)  # timing of a loaded Draw Speed preset
                with gr.Accordion("Âm thanh", open=False):
                    au0 = logic.AudioChoice.from_scene(cfg0)
                    sound = gr.Checkbox(
                        au0.enabled,
                        label="Tiếng móc chỉ (tách mỗi lần chỉ ôm đinh, sột soạt khi đan nhanh)",
                        elem_id="audio-on",
                    )
                    music = gr.File(
                        value=au0.music,
                        label="Nhạc nền (tuỳ chọn: mp3 / wav / m4a…, tự lặp, mờ dần cuối video)",
                        file_types=["audio"],
                        type="filepath",
                        elem_id="audio-music",
                    )
                    music_db = gr.Slider(
                        -40,
                        0,
                        au0.music_gain_db,
                        step=1,
                        label="Âm lượng nhạc nền (dB)",
                        elem_id="audio-music-db",
                    )
                estimate = gr.Markdown()
                with gr.Row():
                    preset_name = gr.Textbox(
                        label="Lưu cả bước 3 thành preset cảnh",
                        placeholder="vd: doc_go_oc_cho_tay_trai",
                        elem_id="preset-name",
                    )
                    save_btn = gr.Button("Lưu preset cảnh", elem_id="save-preset")
                save_status = gr.Markdown()
                with gr.Row():
                    prev_btn = gr.Button("Render xem nhanh (½ độ phân giải, 15 fps)")
                    final_btn = gr.Button("Render bản cuối", variant="primary")
                video = gr.Video(label="Video", interactive=False)
                render_status = gr.Markdown()
                render_files = gr.File(label="Tải về: JSON, TXT, hướng dẫn PDF, MP4", file_count="multiple")

        # ------------------------------------------------------------------ events: steps 1-2
        image.change(on_image, [image, crop_mode], [crop_view, editor, crop_frac])
        crop_mode.change(crop_preview, [image, crop_mode], [crop_view, editor])
        editor.change(on_editor, editor, crop_frac)
        gen_preset.change(
            on_preset,
            gen_preset,
            [color_mode, pins, diameter, pin_note, max_lines, line_weight, min_dist, gamma, clahe],
        )
        color_mode.change(on_color_mode, color_mode, [n_colors, color_pick, pal_btn, pal_view])
        gen_inputs = [
            gen_preset,
            pins,
            diameter,
            max_lines,
            line_weight,
            min_dist,
            gamma,
            clahe,
            algo,
            cutout_bg,
        ]
        pal_btn.click(
            on_palette,
            [image, crop_mode, crop_frac, *gen_inputs, color_mode, n_colors, color_pick],
            [pal_view, pal_note, pal_state],
        )
        pins.input(on_pins, [pins, diameter], [max_lines, line_weight, min_dist, pin_note])
        diameter.input(on_diameter, [pins, diameter], pin_note)
        gen_btn.click(
            on_generate,
            [
                image,
                crop_mode,
                crop_frac,
                gen_preset,
                pins,
                diameter,
                max_lines,
                line_weight,
                min_dist,
                gamma,
                clahe,
                algo,
                cutout_bg,
                color_mode,
                n_colors,
                color_pick,
                pal_state,
            ],  # fmt: skip
            [live, gen_status, gen_files, seq_state],
        )

        # ------------------------------------------------------------------ events: step 3
        look_parts = [
            layout,
            bg_kind,
            wood,
            grain,
            bg_color,
            hand_on,
            handed,
            nails,
            nail_color,
            bracelet,
            ring,
        ]
        speed_parts = [speed, duration, spl, table, pace]
        audio_parts = [sound, music, music_db]
        step3 = [scene, *look_parts, *speed_parts, timing_base, *audio_parts]
        scene.change(on_scene, scene, [*look_parts, *speed_parts, timing_base, *audio_parts, speed_pick])
        for comp in [scene, *look_parts]:
            comp.change(on_look, step3, [look, hand_img, nail_color, wood, grain, bg_color])
        speed.change(
            lambda m: (
                gr.update(visible=m == "duration"),
                gr.update(visible=m == "seconds_per_line"),
                gr.update(visible=m == "segments"),
            ),
            speed,
            [duration, spl, table],
        )
        speed_pick.input(on_speed_pick, speed_pick, [*speed_parts, timing_base])
        save_speed_btn.click(on_save_speed, [speed_name, *step3], [speed_pick, speed_status])
        for comp in [seq_state, *step3]:
            comp.change(on_estimate, [seq_state, *step3], estimate)
        save_btn.click(on_save_scene, [preset_name, *step3], [scene, save_status])

        def on_render_preview(seq_json, *vals, progress=gr.Progress()):
            return on_render(seq_json, vals, True, progress)

        def on_render_final(seq_json, *vals, progress=gr.Progress()):
            return on_render(seq_json, vals, False, progress)

        prev_btn.click(on_render_preview, [seq_state, *step3], [video, render_status, render_files])
        final_btn.click(on_render_final, [seq_state, *step3], [video, render_status, render_files])
    return app


def launch(port: int | None = None, open_browser: bool = True, share: bool = False) -> None:
    """Build and serve the app (blocks)."""
    app = build_app()
    app.queue().launch(
        server_port=port,
        inbrowser=open_browser,
        share=share,
        allowed_paths=[str(Path(logic.OUTPUT_ROOT).resolve())],
    )
