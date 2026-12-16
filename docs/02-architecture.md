# 02. Kiến trúc hệ thống

## 1. Tech stack

| Mục | Lựa chọn | Ghi chú |
|---|---|---|
| Ngôn ngữ | Python 3.12 (64-bit) | Có wheel sẵn trên Windows cho mọi thư viện dưới đây |
| Tính toán | `numpy`, `numba` | numba JIT cho vòng lặp greedy (nhanh 20–100 lần so với Python thuần) |
| Xử lý ảnh | `opencv-python`, `Pillow`, `scikit-image` | Resize, CLAHE, phát hiện khuôn mặt (importance map), SSIM |
| Vẽ chống răng cưa | `skia-python` | Vẽ line/arc/text/ảnh với AA, alpha blending, blur nhanh; fallback: `pycairo` |
| Xuất video | `ffmpeg` (binary) qua pipe stdin, hoặc `imageio-ffmpeg` | Encode H.264 `yuv420p`, CRF 18–20, preset `veryfast` |
| Cấu hình | `pydantic` v2 + `PyYAML` | Validate cấu hình, có default |
| CLI | `typer` | `stringart generate …`, `stringart render …`, `stringart palette …` |
| UI (giai đoạn 4, task 4.1) | `gradio` (≥ 4; đang dùng 6.x) | Upload ảnh, chỉnh tham số, xem preview, bấm Render |
| PDF tờ hướng dẫn | `reportlab` | Bảng số thứ tự đinh như tờ giấy trong video mẫu |
| Test | `pytest`, `pytest-benchmark` | |
| Chất lượng code | `ruff`, `mypy` (tuỳ chọn) | |

> Phương án thay thế (không chọn cho v1): web app TypeScript + Canvas/WebGL + WebCodecs. Ưu điểm là chạy hoàn toàn trên trình duyệt; nhược điểm là xuất video dài, chất lượng cao khó hơn và thuật toán chậm hơn. Có thể port sau khi thuật toán đã ổn định.

## 2. Cấu trúc thư mục

```
stringart-studio/
├─ pyproject.toml
├─ README.md
├─ docs/                      ← đặt bộ tài liệu kế hoạch này vào đây
├─ configs/
│  ├─ generator/
│  │  ├─ default.yaml
│  │  ├─ portrait_200.yaml … portrait_400.yaml
│  │  └─ color_400.yaml      ← preset nhiều màu (task 5.17)
│  └─ scene/
│     ├─ topdown_wood_vertical.yaml     ← giống video mẫu (9:16)
│     ├─ topdown_wood_landscape.yaml, horizontal_wood.yaml, minimal_bg.yaml, <preset lưu từ UI>.yaml
│     └─ speed/                         ← preset Draw Speed (khối timing:) dùng lại với mọi cảnh (UI, 04 §10)
├─ assets/
│  ├─ textures/      (wood_table.jpg, paper.jpg, board_rim.png …)
│  ├─ hands/         (bộ sprite tay: young_female/ = 12 tư thế/khung + 5 mức cánh tay + mask móng + phụ kiện + map relight + hands.json v3; young_female/tilt35/ = cùng bộ nhìn nghiêng 35°, 12 góc phương vị, cho cảnh 3/4)
│  ├─ fonts/         (font số trên vành đinh)
│  └─ audio/         (nhạc nền / tiếng "tách" khi móc chỉ, tuỳ chọn)
├─ src/stringart/
│  ├─ __init__.py
│  ├─ cli.py
│  ├─ config.py                 ← pydantic models (GeneratorConfig, SceneConfig, TimingConfig…), gợi ý tham số theo số đinh
│  ├─ geometry/
│  │  ├─ pins.py                ← toạ độ đinh, quy ước đánh số
│  │  └─ lines.py               ← rasterize dây cung (Xiaolin Wu), cache .npz
│  ├─ generator/
│  │  ├─ darkness.py            ← mô hình tối màu dùng chung (generator + renderer)
│  │  ├─ preprocess.py          ← crop, grayscale, gamma, CLAHE, mask tròn, importance map
│  │  ├─ greedy.py              ← thuật toán v1 (numba)
│  │  ├─ linear.py              ← thuật toán v2 (LS / binary linear)
│  │  ├─ refine.py              ← nhị phân hoá + tìm kiếm cục bộ thêm / bỏ / đổi (v1 và v2)
│  │  ├─ euler.py               ← dây cầu nối + Hierholzer: tập dây thành một sợi liên tục
│  │  ├─ palette.py             ← palette chỉ màu: thủ công / tự động (histogram + lỗi dithering)
│  │  ├─ multicolor.py          ← greedy chung (dây, màu), mỗi màu một sợi liên tục
│  │  ├─ metrics.py             ← MSE, SSIM trên ảnh blur; ΔE00 + SSIM L* cho ảnh màu
│  │  ├─ export.py              ← JSON, TXT, PNG preview
│  │  └─ guide.py               ← tờ hướng dẫn in A4 (PDF, reportlab)
│  ├─ render/
│  │  ├─ canvas.py              ← lớp chỉ tích lũy (thread layer); ColorThreadCanvas cho file nhiều màu
│  │  ├─ scene.py               ← dựng cảnh: bàn, khung, đinh, số
│  │  ├─ hand.py                ← tay người thợ: đặt tay, cử chỉ đi chỉ, chỉ tự do
│  │  ├─ relight.py             ← map relight của sprite tay (albedo / normal / AO / spec / độ cao), mô hình shading
│  │  ├─ cinematic.py           ← chế độ cinematic (thử nghiệm): xuất quỹ đạo tay cho Blender, ghép frame Blender (task 5.11)
│  │  ├─ hand_tilt.py           ← tay trong cảnh nghiêng 3/4: bộ sprite theo góc phương vị, vẽ qua homography (task 5.10)
│  │  ├─ view.py                ← camera nghiêng 3/4: canvas mặt phẳng, homography mặt bàn → màn hình (task 5.10)
│  │  ├─ camera.py              ← zoom/pan/shake
│  │  ├─ timeline.py            ← lập lịch: line nào ở frame nào, Draw Speed
│  │  ├─ compositor.py          ← ghép các lớp thành frame
│  │  ├─ encoder.py             ← pipe frame sang ffmpeg
│  │  └─ audio.py               ← tiếng móc chỉ + nhạc nền, ghép bằng ffmpeg
│  └─ ui/
│     ├─ app.py                 ← Gradio: dựng widget, `python -m stringart ui`
│     ├─ logic.py               ← hàm thuần (preset, config từ widget, crop, job generate/render, ghép cảnh), có test
│     └─ crop_editor.py         ← khung crop thủ công (canvas JS: lăn chuột zoom, kéo ảnh)
├─ run.bat                      ← nhấp đúp: tạo .venv nếu chưa có, cài / cập nhật, mở UI (06 §0)
├─ scripts/
│  ├─ setup.ps1                 ← tạo .venv, cài thư viện, chạy test (-User: chỉ .[ui], không test)
│  ├─ ensure_env.py             ← cài lại khi pyproject.toml đổi (stamp trong .venv), chỉ thư viện chuẩn
│  ├─ tune_presets.py           ← tune preset generator (task 1.9)
│  └─ hands/                    ← blender_hand.py (chạy trong Blender + MPFB2), pack_hand_sprites.py
├─ cache/                       ← precomputed lines (gitignore)
├─ outputs/                     ← kết quả (gitignore)
└─ tests/
   ├─ test_*.py                 ← một file cho mỗi module / tính năng (bản đồ: 08 §3)
   └─ data/ (ảnh chân dung test)
```

## 3. Luồng dữ liệu

```
 ảnh gốc ──► preprocess ──► target (float32, HxW, 0..1, mask tròn) + importance map
                                   │
 GeneratorConfig ──► pins + line cache ──► greedy / linear ──► sequence [p0, p1, …, pK]
                                                                   │
                                             export: .stringart.json, preview.png, guide.pdf
                                                                   │
 SceneConfig + RenderConfig(Draw Speed) ──► timeline ──► frame loop ──► ffmpeg ──► video.mp4
                                                ▲
                                 scene layers, hand animator, camera
```

## 4. Định dạng file kết quả: `*.stringart.json`

```json
{
  "format": "stringart-sequence",
  "version": 1,
  "created_at": "2026-12-10T10:00:00+07:00",
  "source_image": { "file": "portrait.jpg", "sha1": "…", "crop": [x, y, size] },
  "board": {
    "shape": "circle",
    "diameter_mm": 500,
    "num_pins": 200,
    "pin_numbering": { "start_angle_deg": 270, "direction": "ccw", "first_index": 1 }
  },
  "thread": { "color": "#1d2433", "width_mm": 0.15, "opacity": 0.18, "background": "#f4f1ea" },
  "algorithm": {
    "name": "greedy", "version": "1.0",
    "params": { "max_lines": 4000, "line_weight": 46, "min_distance": 15, "resolution": 600, "random_sample": 0, "seed": 42 }
  },
  "stats": { "num_lines": 3712, "thread_length_m": 1580.4, "mse": 0.031, "ssim": 0.41, "elapsed_s": 18.2 },
  "sequence": [1, 87, 12, 143, 56]
}
```

**Quy ước:**
- `sequence` là danh sách đinh theo thứ tự đi chỉ; số đường = `len(sequence) - 1` (phải bằng `stats.num_lines`).
- Schema được kiểm tra bằng model pydantic `generator.export.SequenceFile` (đọc bằng `load_sequence_file`). Key lạ ở cấp trên bị từ chối; `stats` cho phép thêm trường (hiện có `stop_reason`, `face_ssim` khi phát hiện được mặt; với refine / v2 thêm `bridges`, `odd_pins`, `trimmed`, `refine_rounds`, các lỗi `error_*` trước / sau từng pha và `phase_s` = thời gian từng pha); `algorithm.version` là `1.0` cho greedy, `2.0` cho `linear`, và `params` có thêm `linear` / `refine` khi dùng; `algorithm.params` chứa thêm `recent_pins_window`, `score_mode`, `two_phase_split`, `face_importance`, `importance_strength`, `background_weight`, `alpha_background`, `alpha_background_weight`, `tone_weight`, `start_pin` (0-based), `pin_contact`.
- Đánh số đinh mặc định: **bắt đầu từ 1 ở đáy khung, tăng ngược chiều kim đồng hồ** (khớp vành số trong video mẫu: 200/1 ở đáy, 50 bên phải, 100 ở đỉnh, 150 bên trái). Có thể cấu hình (`start_angle_deg`, `direction`, `first_index`) để khớp khung thật đang có.
- Bên trong code luôn dùng index 0-based; chỉ chuyển 1-based khi export và hiển thị.
- Xuất kèm `*.txt` (mỗi dòng một số) để tương thích với tool khác.

### 4.1 Schema v2: nhiều màu chỉ (task 5.15, quyết định 09 §E.5)

File nhiều màu (`thread.colors`) ghi `version: 2`; file đơn sắc vẫn ghi **v1**, bố cục giữ nguyên từng byte (không có key `threads` / `order`). `load_sequence_file` đọc cả hai.

```json
{
  "format": "stringart-sequence",
  "version": 2,
  "thread": { "width_mm": 0.15, "opacity": 0.125, "background": "#ffffff" },
  "algorithm": { "name": "multicolor", "version": "1.0", "params": { "colors": ["#000000", "#c8102e"], "parts": 4, "min_part_lines": 60, "...": "..." } },
  "stats": { "num_lines": 6500, "thread_length_m": 2697.8, "elapsed_s": 22.2, "stop_reason": "max_lines",
             "lines_per_thread": [2981, 1540], "delta_e": 13.86, "ssim_l": 0.625, "face_ssim_l": 0.604 },
  "threads": [
    { "color": "#000000", "name": "black", "sequence": [1, 229, 397] },
    { "color": "#c8102e", "name": "red", "sequence": [201, 376, 203] }
  ],
  "order": [
    {"thread": 1, "start": 0, "end": 1},
    {"thread": 0, "start": 0, "end": 2},
    {"thread": 1, "start": 1, "end": 2}
  ]
}
```

**Quy ước v2:**
- Không có `sequence` cấp trên và không có `thread.color`; mỗi phần tử `threads` là **một sợi liên tục** của một màu (`sequence` là nhãn đinh, gồm đinh bắt đầu; `name` theo `palette.THREAD_COLORS`, `null` với màu tự chọn). Chỉ ghi các màu có dây.
- `order` là các phần theo thứ tự đan (03 §3.5): phần căng các đinh `threads[thread].sequence[start..end]`, tức `end − start` dây; `thread` là vị trí 0-based trong `threads`, `start` / `end` là vị trí trong `sequence` của chỉ đó.
- Validate (`SequenceFile`): mỗi chỉ đúng như `sequence` v1 (nhãn trong khoảng, không dây độ dài 0); `Σ (len(sequence) − 1) = stats.num_lines`; các phần của cùng một chỉ nối tiếp nhau (`start` = `end` của phần trước, phần đầu từ 0) và phủ hết đường đi; v1 không được có `threads` / `order`, v2 không được có `sequence`.
- Truy cập chung cho cả hai bản: `thread_indices()` (đường đi 0-based từng chỉ; v1 là một chỉ), `thread_colors()`, `parts()` (v1 là một phần), `is_multicolor`; `indices()` chỉ dùng cho v1.
- Renderer video đọc v2 từ task 5.16 (04 §3.3): canvas 3 kênh, đổi chỉ giữa các phần.

## 5. File cấu hình mẫu

### `configs/generator/default.yaml`
```yaml
num_pins: 200
max_lines: 4000
line_weight: 46          # 0..255 trên UI ⇔ thread_opacity = line_weight/255 ≈ 0.18
min_distance: 15         # bỏ qua đinh cách đinh hiện tại < 15 vị trí
resolution: 600          # cạnh ảnh làm việc (px) khi tối ưu
recent_pins_window: 20   # không quay lại các đinh trong 20 bước gần nhất
random_sample: 0         # 0 = xét tất cả đinh đích; >0 = lấy mẫu ngẫu nhiên
stop_when_no_gain: true
algorithm: greedy        # greedy | linear (v2, docs/09 §A)
pin_contact: tangent     # dây chạm sườn đinh (board.pin_diameter_mm, 03 §3.1) | center
refine:                  # tinh chỉnh tập dây trên mô hình nhân + nối lại một sợi (03 §5)
  after_greedy: true     # mặc định từ task 5.5; false = greedy thuần
  max_rounds: 20
  time_budget_s: 60
linear: { max_iter: 300, tol: 1.0e-6, max_candidates: 0, memory_limit_mb: 2048 }
thread: { color: "#1d2433", width_mm: 0.15, background: "#f7f5ef", colors: [] }   # colors: palette nhiều màu (03 §3.2), cần nền sáng
preprocess:
  gamma: 1.0
  clahe: true
  invert: false          # true nếu chỉ trắng trên nền đen
  face_importance: true  # tăng trọng số vùng mặt
  importance_strength: 2.0
  background_weight: 0.1  # nền sáng liền vành: hệ số importance, 1 = tắt (03 §2)
  alpha_background: light       # PNG đã tách nền: nền đã tách coi là light | dark (CLI --cutout-bg)
  alpha_background_weight: null # trọng số nền đã tách; null = light 0, dark 0,3
  tone_weight: 0.4        # importance *= B_target^-0.4, 0 = tắt
seed: 42
```

### `configs/scene/topdown_wood_vertical.yaml` (rút gọn, xem đầy đủ ở 04)
```yaml
output: { width: 1080, height: 1920, fps: 30, crf: 19 }
background: { type: texture, file: assets/textures/wood_table.jpg }
board: { diameter_px: 900, center: [540, 1060], face_color: "#f7f5ef", rim_color: "#efe3c2", rim_width_px: 34 }
pins: { style: brass_nail, radius_px: 3.2, labels_every: 5, highlight: { 1: red, 50: blue, 100: red, 150: blue } }
thread: { color: "#1d2433", width_px: 0.9, opacity: 0.18 }
hands: { enabled: true, handedness: right, spool_anchor: [1180, 2100], support_hand: false }   # 04 §5.8
timing: { intro_s: 2.0, outro_s: 3.0, draw_speed: auto, target_duration_s: 24 }
```

## 6. Nguyên tắc thiết kế

1. **Deterministic:** cùng ảnh + cấu hình + seed thì cùng kết quả (để test hồi quy).
2. **Cache mọi thứ tốn kém:** line pixels theo `(num_pins, resolution)`; lớp nền tĩnh của cảnh.
3. **Tách lớp render:** nền tĩnh, lớp chỉ tích lũy, đinh (vẽ đè lên chỉ), dây đang căng, tay người thợ và bóng, overlay. Chỉ lớp động mới vẽ lại mỗi frame.
4. **Đơn vị vật lý trong cấu hình** (mm cho khung/chỉ), chuyển sang px ở một chỗ duy nhất.
5. **CLI trước, UI sau:** mọi tính năng chạy được bằng CLI rồi mới gắn UI.
