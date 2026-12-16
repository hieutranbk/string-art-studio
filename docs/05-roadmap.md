# 05. Lộ trình triển khai

Ước lượng thời gian tính theo một người làm bán thời gian; điều chỉnh theo thực tế. Đánh dấu `[x]` khi xong.

**Trạng thái (2026-12-10):** giai đoạn 0–3 xong (M1–M3); giai đoạn 4 tạm dừng sau 4.1. Chi tiết bàn giao và việc tiếp theo: `08-handoff.md`.

## Giai đoạn 0: Khởi tạo (0,5 ngày)
- [x] Tạo repo `stringart-studio`, cấu trúc thư mục như 02 §2, chép bộ tài liệu vào `docs/`.
- [x] `pyproject.toml`, venv, cài thư viện (06-setup-windows.md; `scripts/setup.ps1`).
- [x] `ruff`, `pytest` chạy được. GitHub Actions (Windows runner): chưa làm (tuỳ chọn).
- [x] Chuẩn bị `tests/data/`: ảnh chân dung (2 ảnh không rõ license chỉ giữ local, xem `.gitignore`); test tự động dùng ảnh tổng hợp nhỏ.

**Nghiệm thu:** `pytest` xanh (test rỗng), `python -m stringart --help` chạy.

## Giai đoạn 1: Generator v1 (4–6 ngày)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 1.1 | `config.py`: pydantic `GeneratorConfig` + load YAML | Sai kiểu thì báo lỗi rõ ràng |
| [x] 1.2 | `geometry/pins.py`: toạ độ, quy ước đánh số, chuyển 0/1-based | `test_pins` pass |
| [x] 1.3 | `geometry/lines.py`: Xiaolin Wu (numba) | `test_lines` pass; benchmark 1 dây < 5 µs |
| [x] 1.4 | `preprocess.py`: crop, grayscale tuyến tính, CLAHE, gamma, mask tròn | Lưu `target.png` để kiểm tra bằng mắt |
| [x] 1.5 | `greedy.py`: vòng lặp 03 §4.3, hàm gain 03 §4.2 | `test_greedy` pass; N=200/4000 dây ≤ 10 s |
| [x] 1.6 | `metrics.py` + `export.py` (JSON, TXT, preview PNG, compare PNG) | JSON đúng schema; preview nhìn ra chân dung |
| [x] 1.7 | CLI `stringart generate img.jpg -c configs/generator/default.yaml -o outputs/` | Chạy end-to-end |
| [x] 1.8 | Importance map vùng mặt + hai pha sum/mean | SSIM vùng mặt tăng so với không dùng (ghi số vào `docs/benchmarks.md`) |
| [x] 1.9 | Tune preset cho 200/240/300/360/400 đinh trên bộ ảnh test | 5 file `configs/generator/portrait_*.yaml` |

**Mốc M1:** từ ảnh chân dung sinh ra sequence + preview đẹp, có thể in ra làm thật.

## Giai đoạn 2: Simulator Level 1, chỉ dây (3–4 ngày)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 2.1 | `encoder.py`: pipe RGBA vào ffmpeg | Xuất được video 3 s màu đơn |
| [x] 2.2 | `scene.py`: nền, bóng khung, mặt khung, vành số, đinh (cache) | Ảnh tĩnh giống bố cục video mẫu |
| [x] 2.3 | `canvas.py`: lớp chỉ tích luỹ, công thức α_render (04 §3.1) | Frame cuối khớp preview (MSE < 1e-3) |
| [x] 2.4 | `timeline.py`: các mode + speed profile `ramp`, `holds`, `markers.json` | Test: tổng số dây commit = K; thời lượng đúng ±1 frame |
| [x] 2.5 | CLI `stringart render x.stringart.json -s configs/scene/minimal_bg.yaml --duration 24` | Video chạy mượt, đúng thời lượng |
| [x] 2.6 | Chi tiết thật: điểm tiếp tuyến đinh, biến thiên dây, dây rung | Đánh giá bằng mắt, so với video mẫu |
| [x] 2.7 | Camera intro/outro, vignette, grain | Intro zoom vành đinh; outro push-in |

**Mốc M2:** video "minimal" dùng được ngay làm video nền.

## Giai đoạn 3: Simulator Level 2, bàn tay (5–8 ngày)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
Hướng: **tay người thợ đi chỉ qua từng đinh** (04 §5). Video mẫu chỉ để tham khảo; không làm tờ hướng dẫn và tay dò hàng (quyết định 2026-12-10).

| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 3.1 | Sprite tay người thợ (04 §5.2): tay nữ trẻ dựng bằng Blender + MPFB2 (CC0), 6 tư thế `pinch`, `pinch_reach`, `wrap_a`, `wrap_b`, `tug`, `rest` + `hands.json`; mask móng, 4 kiểu vòng tay + nhẫn; `render/hand.py` (nạp, kiểm tra, tô nail, phụ kiện, lật gương); `HandsConfig` mới (04 §5.8), bỏ `sheet`/`second_hand_on_sheet` | ≥ 6 tư thế, nền trong suốt sạch; meta hợp lệ (test); preset nail/vòng đổi được |
| [x] 3.2 | `hand.py`: đặt tay theo neo vai, xoay quanh fingertip, giới hạn tốc độ góc, tay thuận (tuỳ chọn đổi tay có trễ), độ cao tay → scale | Không lật/nhảy góc (test tốc độ góc ≤ `max_turn_deg_s`) |
| [x] 3.3 | Cử chỉ đi chỉ ở tốc độ chậm (04 §5.1, §5.4): giật căng → kéo (Bezier, nhấc tay) → vòng đinh (cung ngoài vành, cùng phía `tangent_offset`), đổi sprite, biến thiên kiểu người; commit đúng `line_end` | Ở 1 dây/s nhìn như người thật đi chỉ; vận tốc liên tục giữa các pha |
| [x] 3.4 | Dây căng + chỉ tự do gắn tay (04 §5.6): dây từ điểm tiếp xúc đinh cuối tới fingertip (gấp quanh đinh khi đang vòng), chỉ tự do Bezier chùng ra cuộn, nằm dưới tay | Mọi frame dây căng dính fingertip (≤ 0,5 px) và gốc ở đinh vừa commit |
| [x] 3.5 | Tốc độ cao (04 §5.5): rút gọn cử chỉ theo `d`, spring, motion blur, chuyển mức mượt, `fast_mode` sweep/fade | Ở 200 dây/s tay lướt mượt; không nhảy khi timeline tăng tốc |
| [x] 3.6 | Bóng tay theo độ cao; vẽ tay/bóng/chỉ tự do trong không gian output sau camera (04 §5.7) | Bóng mềm cùng hướng sáng với bóng khung; tay vẫn nét khi intro zoom |
| [x] 3.7 | Mở đầu và kết thúc (04 §5.1): thắt nút đinh đầu trong intro (camera nhắm đinh đầu), quấn chốt + rút tay ở outro; tuỳ chọn tay thứ hai giữ chỉ (`support_hand`) | Intro thấy tay buộc chỉ; frame cuối sạch tay ≥ 2 s |
| [x] 3.8 | Overlay bộ đếm/tiến độ (04 §8) | Bật/tắt được |
| [x] 3.9 | Preset `topdown_wood_vertical`, `topdown_wood_landscape`, `horizontal_wood` với tay người thợ | Video 24 s: bố cục và nhịp tham khảo video mẫu, tay đi chỉ tự nhiên |
| [x] 3.10 | Tay kiểu timelapse thật (04 §5.5.1): lập cử chỉ đủ ba pha trong thời gian thật, mỗi frame lấy mẫu qua `TimelapseClock` (mặc định `fast_mode: timelapse`); nhịp mỏi tay `timing.fatigue` (trôi chậm, dao động từng dây, mỏi dần, nghỉ tay) (04 §7.1) | Ở tốc độ cao tay xuất hiện ở vị trí bất kỳ trên quỹ đạo thật (không chỉ ở vành), mỗi dây commit khi tay đang quấn đúng đinh; tổng thời lượng giữ nguyên |

**Mốc M3 (đạt 2026-12-10):** video có tay người thợ đi chỉ qua từng đinh một cách tự nhiên; bố cục và nhịp tham khảo video mẫu (không tái hiện tờ hướng dẫn). Video: `outputs/presets/einstein_*.mp4`.

## Giai đoạn 4: UI và hoàn thiện (3–5 ngày)
**Tạm dừng sau 4.1 (2026-12-10).** Gợi ý cách làm 4.2–4.5 và các chỗ nối trong code: `08-handoff.md` §7.
- [x] 4.1 Gradio app: upload, crop vuông, chọn preset số đinh, slider (max lines, line weight, min distance, contrast), nút Generate (progress bar, preview cập nhật dần), chọn scene preset, Draw Speed/thời lượng, nút Render (preview nhanh / final), tải JSON/TXT/PDF/MP4.
  - Cài đặt (`src/stringart/ui/`, `python -m stringart ui`): ba cột 1. Ảnh + crop vuông (tự động theo khuôn mặt / giữa ảnh, có ảnh xem vùng sẽ đan; thủ công: khung vuông cố định trên canvas, lăn chuột phóng to / thu nhỏ quanh con trỏ, kéo để di chuyển ảnh, nhấp đúp để vừa khung, `ui/crop_editor.py`), 2. Sinh thứ tự (preset `configs/generator` + thanh **Số đinh 60–600** (giới hạn `MAX_PINS` từ 2026-12-14) và đường kính khung (mm), kéo số đinh thì số dây / độ đậm / khoảng cách đinh nhảy về gợi ý, kèm dòng khoảng cách đinh thật và cảnh báo khi quá dày (03 §4.5.1); slider số dây, độ đậm, khoảng cách đinh, tương phản = gamma + CLAHE; preview vẽ lại mỗi 250 dây bằng mô hình tối màu chung qua callback `snapshot` của greedy), 3. Video (preset cảnh = bộ cấu hình bước 3, ghép từ các phần rồi lưu thành preset mới (04 §10); mục **Bố cục và nền bàn**: 3 bố cục topdown dọc / topdown ngang / horizontal lệch phải, bàn gỗ 6 loại + hướng vân hoặc màu trơn, ảnh xem trước; mục **Bàn tay người thợ**: bật/tắt, tay phải/trái, sơn móng 7 kiểu gồm màu tự chọn, vòng tay 5 kiểu, nhẫn, ảnh xem trước bàn tay; Draw Speed: theo preset / tổng thời lượng / giây mỗi dây tốc độ đều / theo từng đoạn % số dây (bảng, profile `segments`, 04 §7.1), lưu / chọn **preset Draw Speed riêng** trong `configs/scene/speed/` để dùng lại với mọi cảnh, bật tắt nhịp người thật, ước tính độ dài video, lưu thành preset cảnh mới; nút Render xem nhanh ½ độ phân giải 15 fps / bản cuối, thanh tiến độ theo frame).
  - Output mỗi lần sinh: `outputs/ui/<tên ảnh>_<thời điểm>/`. Tải về JSON, TXT, PDF hướng dẫn (task 4.2), ảnh preview/so sánh, MP4.
  - Kiểm tra trên trình duyệt thật (Chrome headless điều khiển qua DevTools Protocol): lăn chuột 3 nấc + kéo → generator nhận đúng crop đã chỉnh; chế độ từng đoạn ước tính đúng (4500 dây → 285 s), lưu preset rồi nạp lại hiện lại bảng.
  - Nghiệm thu: chạy server thật, điều khiển qua `gradio_client` (Tesla, 4500 dây: sinh 6,6 s, render xem nhanh 24 s video trong 7 s); `tests/test_ui.py`.
- [x] 4.2 `guide.pdf` (reportlab) (xong 2026-12-16, 03 §7.1): `generator/guide.py`, ghi cùng mọi lần generate (v1 và v2), CLI `stringart guide <json>`, UI thêm vào danh sách tải về.
  - Nghiệm thu: `outputs/guide_4_2/` (Einstein 4000 dây: 15 trang; Taylor màu 7758 dây, 8 phần: 29 trang); ghi PDF 0,3 s, khoảng 0,6 MB.
- [x] 4.3 Âm thanh: tick SFX + nhạc nền (xong 2026-12-16, 04 §8.1): `render/audio.py`, khối `audio:` của cảnh (4 preset có tay bật tiếng móc chỉ), CLI `render --audio/--no-audio --music`, UI mục **Âm thanh** ở bước 3.
  - Nghiệm thu: `outputs/audio_4_3/` (`einstein_sfx.mp4` 4000 dây: tách rời ở các dây chậm, sột soạt + tách thưa khi đan nhanh; `taylor_color_music.mp4` màu + nhạc nền lặp và mờ dần; ảnh dạng sóng `*.waveform.png`).
- [ ] 4.4 Nhập sequence từ tool khác (TXT/CSV), dùng Simulator độc lập.
- [x] 4.5 Đóng gói Windows (xong 2026-12-16, 06 §0): `run.bat` nhấp đúp (lần đầu `scripts/setup.ps1 -User` tạo `.venv` + cài `.[ui]`; các lần sau `scripts/ensure_env.py` chỉ cài lại khi `pyproject.toml` đổi; mở UI). Không dùng pyinstaller. Nghiệm thu: clone sạch → `run.bat` → UI trả lời HTTP.

**Mốc M4:** người không biết code dùng được trọn quy trình.

## Giai đoạn 5: Nâng cao
Ba hướng ưu tiên (người dùng chọn 2026-12-13), nghiên cứu và thiết kế chi tiết: **`09-advanced-plan.md`**. Quyết định đã chốt (09 §E): không cầu nối vòng ngoài vành; sprite Level 3 30–80 MB trong git; nhiều màu chỉ trên nền sáng; `scipy` là dependency chính; schema v2 cho nhiều màu.

### 5A. Generator v2: tối ưu tuyến tính + đường Euler (09 §A)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 5.1 | `linear.py`: ma trận A' miền log (rasterize numba, `scipy.sparse` CSC float32), tỉa ứng viên, ước lượng bộ nhớ | `exp(−A'x)` khớp `render_brightness` (< 1e-6); 200 đinh dựng < 10 s, < 200 MB |
| [x] 5.2 | Giải nới lỏng projected gradient / FISTA (numba); `scipy.sparse.linalg.lsmr` làm mốc so sánh | Lỗi giảm đơn điệu; lỗi trong 1% so với LSMR đã cắt về [0, 1]; 200 đinh < 30 s |
| [x] 5.3 | `refine.py`: nhị phân hoá top-K + tìm kiếm cục bộ thêm / bỏ / đổi trên mô hình nhân (dùng được cho greedy) | Lỗi không tăng; đo SSIM khi áp lên greedy v1 |
| [x] 5.4 | `euler.py`: liên thông + ghép đỉnh lẻ bằng dây cầu nối (chi phí Δlỗi) + Hierholzer | Mọi cạnh đi đúng một lần; số cầu nối được ghi và đo ΔSSIM |
| [x] 5.5 | Tích hợp `algorithm: linear` (config, CLI, UI, stats) + benchmark v2 vs greedy (7 ảnh, 200/400 đinh) | Bảng trong `benchmarks.md`; chọn thuật toán mặc định theo số đo |

### 5B. Tay 3D từ Blender, Level 3 (09 §B)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 5.7 | Blender: pass albedo / normal / AO / spec / height; packer + `hands.json` v2 tương thích ngược (xong 2026-12-14, 09 §B.4) | Albedo × shading với hướng sáng gốc khớp ảnh beauty (< 3/255 trung bình) |
| [x] 5.8 | Relight lúc chạy theo hướng sáng của cảnh (numba), nail / phụ kiện relight cùng (xong 2026-12-14, 09 §B.5) | Hướng sáng trên tay giữ nguyên (±10°) khi tay xoay −90…+90°; thêm ≤ 2 ms mỗi frame |
| [x] 5.9 | Mở rộng tư thế: mức với tới bằng IK thật, chuỗi khung hình quấn đinh / giật căng, chọn theo tiến độ pha (xong 2026-12-14, 09 §B.6) | Bỏ được phần lớn việc kéo dài cánh tay (≤ 40 px thấy được, mọi đinh, 4 preset); contact sheet liền mạch; test tay xanh |
| [x] 5.10 | (tuỳ chọn) Sprite theo góc nhìn nghiêng cho bố cục 3/4 (xong 2026-12-15, 09 §B.7) | Phối cảnh đúng |
| [x] 5.11 | (thử nghiệm) Chế độ cinematic: quỹ đạo → Blender IK → EEVEE từng frame → ghép (xong 2026-12-15, 09 §B.8) | Intro 2 s render được; đo s/frame |

### 5C. Nhiều màu chỉ (09 §C)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 5.12 | `darkness.py` nhiều kênh (mô hình lọc màu, chỉ nền sáng), đơn sắc là trường hợp riêng (xong 2026-12-15, 03 §3.2) | Đơn sắc trùng từng bit với v1; config nền quá tối bị từ chối với thông báo rõ |
| [x] 5.13 | `palette.py`: palette thủ công + tự động (histogram + lỗi dithering, trên vùng nhân vật) | Ảnh tổng hợp 3 màu chọn lại đúng 3 màu; màu nền đã tách không vào palette (xong 2026-12-15, 03 §3.3) |
| [x] 5.14 | `multicolor.py`: greedy chung (dây, màu), importance chung với đơn sắc (nền đã tách thấp), mỗi màu một đường liên tục; metrics ΔE00 + SSIM L* trên vùng nhân vật (xong 2026-12-15, 03 §3.4) | Số đo trên 3 ảnh màu trong benchmarks |
| [x] 5.15 | Schema `*.stringart.json` v2 (threads + order), TXT theo phần màu, vẫn đọc v1 (xong 2026-12-15, 02 §4.1) | Validate schema; JSON v1 render như cũ |
| [x] 5.16 | Renderer màu: canvas 3 kênh, thứ tự phần màu, tay đổi chỉ, cuộn chỉ theo màu (xong 2026-12-15, 04 §3.3) | Frame cuối khớp preview (MSE < 1e-3) |
| [x] 5.17 | UI + preset màu + benchmark tổng (xong 2026-12-15, preset `color_400`, 08 §5) | Trọn quy trình màu trong UI |

### 5D. Pin sides: 2N móc, quấn chỉ chính xác (09 §F, kế hoạch, chưa xếp lịch)
| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [ ] 5.18 | Đo trước: đổi chiều quấn trên lời giải có sẵn, R 600 / 1200 / 2048, vân ở tâm | Số đo; chỉ làm `free` nếu được ≥ +0,005 SSIM hoặc vân giảm rõ |
| [ ] 5.19 | Hình học 4 tiếp tuyến theo chiều quấn, `wrap_endpoints`, render nhận `wraps` | `minimal` trùng từng bit với hiện tại |
| [ ] 5.20 | Greedy (đơn sắc + màu) trên (đinh, σ): chế độ `fixed` / `free` | Tổng gain bằng độ giảm lỗi ở chế độ tiếp tuyến |
| [ ] 5.21 | `linear` / `refine` theo kiểu nối; Euler trên nửa đinh với cầu nối thật | Đường đi thoả điều kiện cân bằng nhóm |
| [ ] 5.22 | Schema `wraps` tuỳ chọn, TXT ↻/↺, canvas + tay quấn theo σ | File cũ render như trước; frame cuối khớp preview |
| [ ] 5.23 | UI "Kiểu quấn đinh" + benchmark 3 chế độ | Bảng benchmark |

### Backlog giai đoạn 5 (chưa xếp lịch)
- Khung vuông / elip; hoa văn hình học (Mandala / Spirograph) sinh theo quy luật toán học (không cần ảnh); chữ / biểu tượng tối giản.
- Port Simulator sang web (Canvas / WebGL + WebCodecs) để chia sẻ online.
- Tối ưu khả vi trên GPU (kiểu MöbiuString 2026), nếu có GPU.

## Rủi ro và cách giảm thiểu
| Rủi ro | Giảm thiểu |
|---|---|
| Chân dung nhìn "bẩn", không rõ mặt | Importance map, tiền xử lý xoá nền, tune α và số dây; benchmark có ảnh so sánh |
| Video cuối khác preview | Dùng chung mô hình tối màu + test MSE tự động |
| Tay trông giả, "dán" lên | Bóng mềm thay đổi theo độ cao tay, motion blur, ánh sáng sprite cùng hướng với cảnh, biến thiên nhịp kiểu người; dây căng luôn dính đầu ngón tay; ưu tiên tự chụp tay thật cùng điều kiện ánh sáng |
| Render chậm | Cache lớp tĩnh, vẽ tích luỹ, chế độ preview, đo profile (`py-spy`) |
| License code tham khảo (AGPL) | Chỉ học ý tưởng từ bài viết, tự cài đặt lại; ghi nguồn trong README |
| Quyền ảnh/chân dung | Chỉ dùng ảnh có quyền; ghi chú trong UI |
