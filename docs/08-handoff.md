# 08. Trạng thái và hướng dẫn tiếp tục (bàn giao)

Cập nhật: 2026-12-16, sau task 4.2. Đọc file này trước khi tiếp tục trên máy khác hoặc trong một phiên Claude Code mới.

## 1. Đang ở đâu

| Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| 0. Khởi tạo | Xong | Chưa có CI (GitHub Actions), tuỳ chọn |
| 1. Generator v1 (greedy) | Xong, mốc M1 | Preset `portrait_200…400`; số đinh tuỳ ý 60–600 (tối đa 600) có gợi ý tham số (03 §4.5.1) |
| 2. Simulator Level 1 | Xong, mốc M2 | Cảnh, lớp chỉ, timeline, camera, hậu kỳ, encoder |
| 3. Tay người thợ | Xong, mốc M3 | Sprite Blender + MPFB2, cử chỉ đi chỉ, **timelapse** (3.10), nhịp mỏi tay, intro/outro, overlay, 3 preset |
| 4. UI và hoàn thiện | Đang làm | 4.1 Gradio app xong; **4.2 xong** (2026-12-16, `guide.pdf`, `generator/guide.py`, CLI `guide`); **4.3 xong** (2026-12-16, âm thanh `render/audio.py`, 04 §8.1); **4.5 xong** (2026-12-16, `run.bat` + `scripts/ensure_env.py`, 06 §0); 4.4 chưa làm |
| 5. Nâng cao | Đã lên plan (2026-12-13), chưa code | `09-advanced-plan.md`: 5A Generator v2, 5B tay Level 3, 5C nhiều màu; quyết định đã chốt ở 09 §E; **5A xong** (5.1–5.5: ma trận miền log, FISTA, `refine.py`, `euler.py`, tích hợp `algorithm: linear`; mặc định mới greedy + refine, 09 §A.4); 5B: **5.7–5.10 xong** (pass relight + `hands.json` v2, relight lúc chạy theo hướng sáng cảnh, bộ v3 hai lớp: cánh tay theo mức với tới IK + chuỗi khung quấn / giật, cảnh nghiêng 3/4 + bộ sprite `tilt35` theo 12 góc phương vị, chế độ cinematic thử nghiệm: tay Blender từng frame cho intro, 09 §B.4–B.8); **5B xong**; 5C: **5.12–5.14 xong** (mô hình lọc màu nhiều kênh trong `darkness.py`, 03 §3.2; `palette.py` + CLI `palette`, 03 §3.3; `multicolor.py` greedy (dây, màu) + ΔE00 / SSIM L*, 03 §3.4); **5.15 xong** (schema v2 `threads` + `order`, TXT theo phần màu, `generate --colors`, 02 §4.1, 03 §3.5); **5.16 xong** (`ColorThreadCanvas`, quãng đổi chỉ `timing.color_change_s`, tay theo từng phần `PartHands`, 04 §3.3); **5.17 xong** (khối "Chỉ màu" trong UI, preset `color_400`, `generate --colors auto`); **5C xong**. Tiếp theo: giai đoạn 4 còn lại (4.2–4.5) hoặc backlog giai đoạn 5 |

- Test: `python -m pytest -q -m "not slow"` → 398 test nhanh; `python -m pytest -q -m ""` → 417 (thêm 19 test `slow` chạm ffmpeg / render). Ruff sạch (2026-12-15, sau 5.11).
- Số liệu đo: `docs/benchmarks.md` (theo từng task).
- Video nghiệm thu không nằm trong git (`outputs/`, `*.mp4` bị ignore); tạo lại bằng lệnh ở §4.

## 2. Thiết lập máy mới

1. Cài Python 3.12, Git, FFmpeg (`winget install Gyan.FFmpeg`), VS Code + Claude Code (06 §1).
2. `git clone` rồi `.\scripts\setup.ps1` (tạo `.venv`, `pip install -e ".[dev,ui]"`, chạy test).
3. Kiểm tra: `python -m stringart --help`, `python -m pytest -q`.
4. Ảnh test: `tests/data/Taylor_Swift.jpg` và `michael_jackson.jpg` **không có trong git** (không rõ license, xem `.gitignore`). Test tự động không cần chúng; chỉ các số đo cũ trong benchmarks dùng chúng. Tự chép vào nếu muốn đo lại cùng bộ ảnh.
5. Blender 5.x + MPFB2 **chỉ cần khi sinh lại sprite tay** (06 §9). Sprite đã nằm sẵn ở `assets/hands/young_female/`.
6. Chrome hoặc Edge: chỉ cần nếu muốn kiểm thử UI trên trình duyệt thật (§5).

## 3. Bản đồ code

| Module | Trách nhiệm | Test chính |
|---|---|---|
| `config.py` | Mọi pydantic model + load YAML (dotted overrides); `recommended_generator_params`, `pin_gap_mm` | `test_config`, `test_pin_count` |
| `geometry/pins.py`, `lines.py` | Toạ độ đinh (0-based, đánh số hiển thị 1-based), rasterize dây (Xiaolin Wu, numba) | `test_pins`, `test_lines` |
| `generator/` | `preprocess` (crop mặt, CLAHE, importance) → `greedy` (numba, callback `progress` / `snapshot`) → [`v2.refine_greedy`] → `export` (JSON/TXT/PNG) + `guide` (PDF hướng dẫn, 03 §7.1); `darkness.py` = **mô hình tối màu dùng chung** | `test_preprocess`, `test_greedy`, `test_export`, `test_metrics` |
| `generator/linear.py`, `refine.py`, `euler.py`, `v2.py` | v2 (09 §A): ma trận miền log + FISTA, nhị phân hoá + tìm kiếm cục bộ, dây cầu nối + Hierholzer; `v2.py` ghép thành `solve_linear` / `refine_greedy` (tiến độ theo pha, `V2_PROGRESS_TOTAL`) | `test_linear_*`, `test_refine`, `test_euler`, `test_v2` |
| `render/scene.py` | Lớp tĩnh: bàn (gỗ thủ tục 6 loại / màu trơn), khung, vành số, đinh (tự thu nhỏ khi dày đinh) | `test_scene` |
| `render/canvas.py` | Lớp chỉ tích luỹ, dây căng / chỉ tự do (`draw_strand`) | `test_canvas*`, `test_hand_thread` |
| `render/timeline.py` | Draw Speed: modes, profile `ramp` / `custom` / `segments`, `fatigue`, holds, markers | `test_timeline`, `test_ui` (segments) |
| `render/hand.py` | Sprite tay + tô nail/phụ kiện, `HandRig` (đặt tay), `LineGesture`/`HandMotion` (cử chỉ), `TimelapseClock`, `HandAnimator` (timelapse hoặc lướt vành), intro/outro, support hand, bóng | `test_hand_*` |
| `render/camera.py`, `compositor.py`, `encoder.py` | Camera intro/outro + rung, hậu kỳ, overlay, pipe ffmpeg | `test_camera_post`, `test_overlay`, `test_encoder` |
| `render/__init__.py` | `render_video` (pipeline frame, 04 §9), `scale_scene` / `preview_scene` | `test_render`, `test_presets` |
| `render/audio.py` | Âm thanh (task 4.3, 04 §8.1): `synth_tick`, `sfx_track` (tách / sột soạt theo tốc độ móc), `mux_command` / `add_audio` (ffmpeg, `-c:v copy`) | `test_audio.py` |
| `cli.py` | `generate`, `render`, `ui` | `test_cli`, `test_pin_count` |
| `ui/logic.py` | **Mọi logic UI, không import Gradio**: preset, config từ widget, crop, job generate (thread + snapshot; nhiều màu: tiến độ theo số dây), chế độ chỉ màu + palette (`pick_palette`, `palette_sheet`), ghép cảnh (bố cục, nền, tay, Draw Speed), lưu preset | `test_ui` |
| `ui/app.py` | Chỉ dựng widget Gradio và nối sự kiện | `test_ui::test_app_builds` |
| `ui/crop_editor.py` | Khung crop thủ công (canvas JS trong `gr.HTML`) | `test_ui::test_crop_editor_values` |
| `render/view.py`, `render/hand_tilt.py` | Cảnh nghiêng 3/4 (task 5.10): `TiltView` (camera pinhole, canvas mặt phẳng, homography mặt bàn → màn hình, `project3`); `TiltHandSet` / `TiltDrawer` (bộ sprite theo góc phương vị, chọn góc có trễ, vẽ qua homography + hiệu chỉnh điểm neo cao) | `test_view.py`, `test_hand_tilt.py` |
| `render/relight.py` | Map relight của sprite tay (giải mã, lật gương), mô hình shading, fit hệ số (task 5.7); relight theo hiệu lúc chạy + kernel numba (`PackedRelight`, task 5.8) | `test_relight.py`, `test_hand_relight.py` |
| `render/cinematic.py` | Chế độ cinematic (task 5.11, thử nghiệm): `export_track` (phát lại animation tay → `track.json`), `CinematicFrames` (đọc frame Blender, sơn móng, ma trận đặt), `draw_image`; `render_video(hand_frames=…)`, CLI `cinematic-track` / `render --hand-frames` | `test_cinematic.py` |
| `scripts/hands/` | Sinh sprite tay trong Blender (beauty + pass relight, mức với tới `arm_*`, khung nội suy, bộ nghiêng `--tilt`), đóng gói `hands.json` v3 + fit shading; `blender_cinematic.py` render tay từng frame theo `track.json` | (chạy tay) |
| `scripts/tune_presets.py` | Tune preset generator (task 1.9) | (chạy tay) |

Cấu hình:
- `configs/generator/*.yaml`: preset generator.
- `configs/scene/*.yaml`: preset cảnh. Bốn preset có sẵn (`topdown_wood_vertical`, `topdown_wood_landscape`, `horizontal_wood`, `minimal_bg`) được UI bảo vệ khỏi ghi đè. Các file khác trong thư mục này là preset người dùng lưu từ UI (dữ liệu cá nhân, chỉ commit khi người dùng muốn).
- `configs/scene/speed/*.yaml`: preset Draw Speed (khối `timing:`); có sẵn `tung_doan_vi_du`.

## 4. Lệnh hay dùng

```powershell
python -m pytest -q                           # test nhanh
python -m pytest -q -m ""                     # cả test slow (ffmpeg)
python -m ruff check src tests; python -m ruff format src tests
python -m stringart generate tests\data\Tesla.jpeg -c configs\generator\portrait_200.yaml -o outputs\tesla
python -m stringart generate tests\data\Tesla.jpeg -c configs\generator\portrait_200.yaml --pins 600 -o outputs\tesla600
python -m stringart generate tests\data\Tesla.jpeg -c configs\generator\portrait_200.yaml -a linear -o outputs\tesla_v2   # --no-refine: greedy thuần
python -m stringart render outputs\tesla\Tesla.stringart.json --preset topdown_wood_vertical --preview
python -m stringart palette tests\data\Taylor_Swift_background_removed.png -k 4 -o outputs\palette   # --colors black,red,#1f4fbf: thủ công
python -m stringart generate tests\data\Taylor_Swift_2__background_removed.png --pins 400 --colors black,dark_brown,red,skin -o outputs\mc   # nhiều màu -> schema v2
python -m stringart generate tests\data\Taylor_Swift_2__background_removed.png -c configs\generator\color_400.yaml --colors auto -o outputs\mc   # preset màu + palette tự động (auto:K)
python -m stringart ui                        # http://127.0.0.1:7860 (--port, --no-browser, --share)
```

## 5. Kiểm thử UI

Ba lớp, từ nhanh tới chậm:
1. **`tests/test_ui.py`**: test hàm thuần trong `ui/logic.py` + `build_app()` dựng được. Khi thêm tính năng UI, đặt logic vào `logic.py` để test được không cần trình duyệt.
2. **API thật qua `gradio_client`** (đã có trong venv): chạy `python -m stringart ui --port 7861 --no-browser`, rồi `Client("http://127.0.0.1:7861/")`, `client.view_api(return_format="dict")` để xem tên endpoint (tên hàm callback, ví dụ `/on_generate`, `/on_render_preview`). Lưu ý:
   - Input `gr.State` **không** xuất hiện trong API, nhưng được giữ theo phiên của client. Ví dụ gọi `/on_generate` trước thì `/on_render_preview` thấy `seq_state`.
   - In tiếng Việt ra console Windows cần `PYTHONIOENCODING=utf-8`.
   - Quy trình màu (task 5.17): `/on_palette` (ảnh, crop, 10 tham số generator, chế độ màu, số màu, màu tự chọn) trả ảnh palette + mô tả và lưu palette vào state; `/on_generate` cùng tham số dùng lại palette đó; `/on_scene` trả `gr.update` (lấy `value`) để điền bố cục / nền cho `/on_render_preview`. Đã chạy trọn trên Taylor_Swift_2 đã tách nền (`color_400`): palette 3,5 s, sinh 34 s, render preview 60 s video trong 16 s.
3. **Trình duyệt thật (Chrome headless + DevTools Protocol)**, cho các tương tác JS như con lăn và kéo ở crop editor:
   - Mở Chrome với `--headless=new --remote-debugging-port=9333`, lấy `webSocketDebuggerUrl` từ `http://127.0.0.1:9333/json`.
   - Dùng `Input.dispatchMouseEvent` (`mouseWheel`, `mousePressed` / `mouseMoved` / `mouseReleased`), `DOM.setFileInputFiles` để upload, `Page.captureScreenshot` để chụp. Toạ độ chuột là toạ độ viewport; vùng `clip` khi chụp là toạ độ trang (cộng `scrollY`).
   - Client WebSocket tối thiểu viết bằng thư viện chuẩn là đủ (không cần thêm playwright / selenium). Các widget có `elem_id` (`crop-editor`, `num-pins`, `speed-table`, `scene-preset`, `layout`, `hand-preview`, …) để chọn phần tử.
   - Gõ vào dropdown Gradio bằng `Input.insertText` sẽ chèn thêm vào giá trị cũ. Muốn kiểm tra callback của dropdown thì gọi qua `gradio_client`.

## 6. Bẫy đã gặp (đọc trước khi sửa)

- **Dây chạm sườn đinh (`pin_contact: tangent`, mặc định, 03 §3.1):** preview, metrics, canvas của greedy và canvas cuối của v2 dùng điểm tiếp xúc, còn ma trận dây của refine / euler vẫn nối tâm đinh. Test kiểm bất biến chính xác của mô hình tâm đinh (tổng gain = độ giảm sai số, lỗi refine = lỗi greedy) phải đặt `pin_contact="center"`; so sánh canvas với `render_brightness` thì truyền `contact_radius(cfg)`.

- **Gradio `gr.Image(type="filepath")` mặc định `image_mode="RGB"`:** Gradio chuyển PNG RGBA sang RGB và lưu file mới, làm **mất alpha** của ảnh đã tách nền. Ô ảnh gốc đặt `image_mode=None` để nhận nguyên file upload (bộ đọc của generator tự xử lý EXIF).
- **Gradio 6.33, `gr.HTML`:** prop tuỳ biến (`gr.HTML(..., foo=...)` hay `gr.update(props=...)`) **không tới được** template / `js_on_load`. Vì vậy crop editor truyền dữ liệu cả hai chiều qua `value`:
  - Python → JS: JSON `{"img": dataURL}`.
  - JS → Python: chuỗi `"cx,cy,size"`.

  Template không dùng `${value}`, nên đổi `value` không làm vẽ lại canvas.
- **Gradio `gr.Progress`:** chỉ được inject khi nó là tham số có default trong chữ ký hàm callback (lambda không được). Ruff B008 đã cho phép `gradio.Progress` trong `pyproject.toml`. `gr.Dataframe` dùng `column_count` (không phải `col_count`).
- **Sự kiện Slider:** `.change` chạy cả khi đổi giá trị bằng code; dùng `.input` cho thao tác của người dùng (ví dụ "Số đinh" tự gợi ý tham số mà không đè giá trị preset vừa nạp).
- **numba cache:** khi sửa một hàm njit được hàm njit ở module khác gọi, xoá `*.nbi` / `*.nbc` trong `__pycache__` để tránh chạy code cũ khi đo benchmark.
- **Mô hình tối màu duy nhất** (`generator/darkness.py`): mọi chỗ vẽ chỉ (preview, video, preview UI) đều đi qua đây. Đừng viết công thức thứ hai.
- **Timelapse** (04 §5.5.1): cử chỉ tay lập theo *thời gian thật*; `HandAnimator.motion` dùng mốc thời gian thật, nên luôn đi qua `HandAnimator.real_time(t)` / `knot_pins(t)` / `exit_progress(t)` khi có thời gian video. Test kiểm tra ngữ nghĩa thời gian video của chế độ lướt vành phải đặt `fast_mode: sweep`.
- **Aliasing timelapse:** số frame mỗi dây là số nguyên (ví dụ 0,1 s ở 30 fps) thì frame luôn rơi vào cùng pha cử chỉ. `timing.fatigue` phá hiện tượng này; test dùng nhịp không chia hết (0,11 s).
- **Texture gỗ:** `assets/textures/` chưa có file ảnh, nên vân gỗ luôn sinh bằng thủ tục. UI bỏ `background.file` khi người dùng chọn loại gỗ.
- **Shell trên Windows (Git Bash) khi làm với Claude Code:** heredoc dài có dấu `'` hoặc `\n` dễ hỏng. Với các bản vá nhiều dòng, ghi script Python vào file tạm rồi chạy, hoặc dùng công cụ Edit.

## 7. Việc tiếp theo

Giai đoạn 4 còn lại (05):
- **4.2 `guide.pdf`**: xong (2026-12-16, 03 §7.1). Xem PDF thành ảnh để kiểm tra bố cục: Chrome headless không hiển thị PDF; dùng tạm `pypdfium2` cài ngoài venv (`pip install --target <thư mục tạm>`), không thêm vào dependency.
- **4.3 Âm thanh**: xong (2026-12-16, 04 §8.1). ffmpeg đi kèm `imageio-ffmpeg` không có ffprobe: test đọc danh sách stream bằng `ffmpeg -i` (`tests/test_audio.py: _kinds`).
- **4.4 Nhập sequence từ tool khác** (TXT/CSV → `*.stringart.json`): dùng `geometry/pins.py` cho quy ước đánh số; sau đó `stringart render` dùng được ngay.
- **4.5 Đóng gói Windows**: xong (2026-12-16, 06 §0). `run.bat` ở gốc repo → `scripts/setup.ps1 -User` khi chưa có `.venv` → `scripts/ensure_env.py` (cài lại khi hash `pyproject.toml` / extras khác stamp `.venv/.stringart-install`) → `python -m stringart ui %*`. Không dùng pyinstaller (gói quá nặng, cache numba cần thư mục ghi được). `run.bat` phải giữ CRLF (`.gitattributes`; test kiểm tra). Trong Git Bash gọi `./run.bat ...`, không phải `cmd //c "run.bat ..."`.

Hạn chế đã biết / backlog:
- Tay trái trên bố cục `horizontal` (khung lệch phải) phải vươn qua phần chừa chữ. Cấu hình hợp lệ nhưng kém đẹp; có thể thêm bố cục khung lệch trái.
- Số đinh tối đa 600 (`config.MAX_PINS`, quyết định 2026-12-14); trên 600 đinh không hỗ trợ, không test. 600 đinh trên khung 500 mm quá dày để đóng thật (UI / CLI cảnh báo, gợi ý khung ≥ 580 mm).
- Chưa có CI; chưa có test end-to-end UI trên trình duyệt trong repo (cách làm ở §5).
- Mặc định `refine.after_greedy: true`: chuỗi cuối khác chuỗi greedy mà preview trực tiếp trên UI vẽ dần (refine đổi tập dây rồi nối lại); sinh 200 đinh mất ~6–7 s thay vì ~1 s.

## 8. Quy trình làm việc (đã dùng suốt dự án)

- Mỗi task: `/task N` (skill trong `.claude/`): đọc spec → kế hoạch ngắn → test + code → `pytest` + `ruff` → nghiệm thu, đưa ảnh/video vào `outputs/` → đánh dấu `[x]` trong 05, ghi `docs/benchmarks.md` → tóm tắt bằng tiếng Việt + đề xuất commit message.
- Chỉ commit khi người dùng đồng ý. Nhánh `feat/<task>`, merge fast-forward vào `master`, push khi được yêu cầu. Commit message theo Conventional Commits, tiếng Anh.
- Mọi thay đổi thiết kế phải sửa tài liệu `docs/` tương ứng trong cùng commit.
