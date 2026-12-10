# 05. Lộ trình triển khai

Ước lượng thời gian tính theo một người làm bán thời gian; điều chỉnh theo thực tế. Đánh dấu `[x]` khi xong.

## Giai đoạn 0: Khởi tạo (0,5 ngày)
- [ ] Tạo repo `stringart-studio`, cấu trúc thư mục như 02 §2, chép bộ tài liệu vào `docs/`.
- [ ] `pyproject.toml`, venv, cài thư viện (06-setup-windows.md).
- [ ] `ruff`, `pytest` chạy được; GitHub Actions (Windows runner) chạy test, tuỳ chọn.
- [ ] Chuẩn bị `tests/data/`: 3–5 ảnh chân dung có quyền sử dụng, 1 ảnh đường chéo tổng hợp.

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
| 3.1 | Chụp/chuẩn bị sprite tay (04 §5.1 phương án A) + file meta | ≥ 6 tư thế, nền trong suốt sạch |
| 3.2 | `hand.py`: đặt tay theo neo vai, xoay quanh fingertip, chọn tay trái/phải | Không lật/nhảy góc bất thường |
| 3.3 | Chuyển động tốc độ thấp: Bezier + easing + móc đinh + đổi sprite | Ở 1 dây/s nhìn tự nhiên |
| 3.4 | Tốc độ cao: spring + motion blur | Ở 200 dây/s tay lướt mượt, không giật |
| 3.5 | Dây đang căng + đoạn chỉ tự do ra cuộn | Dây luôn nối đúng đinh cuối và đầu ngón tay |
| 3.6 | Bóng tay | Bóng mềm, cùng hướng sáng với bóng khung |
| 3.7 | Tờ hướng dẫn trong cảnh + tay thứ hai dò hàng | Hàng tô sáng khớp bước hiện tại |
| 3.8 | Overlay bộ đếm/tiến độ | Bật/tắt được |
| 3.9 | Preset `topdown_wood_vertical` | Video 24 s tương tự video mẫu |

**Mốc M3:** video giống video mẫu về bố cục và cảm giác.

## Giai đoạn 4: UI và hoàn thiện (3–5 ngày)
- [ ] 4.1 Gradio app: upload, crop vuông, chọn preset số đinh, slider (max lines, line weight, min distance, contrast), nút Generate (progress bar, preview cập nhật dần), chọn scene preset, Draw Speed/thời lượng, nút Render (preview nhanh / final), tải JSON/TXT/PDF/MP4.
- [ ] 4.2 `guide.pdf` (reportlab).
- [ ] 4.3 Âm thanh: tick SFX + nhạc nền.
- [ ] 4.4 Nhập sequence từ tool khác (TXT/CSV), dùng Simulator độc lập.
- [ ] 4.5 Đóng gói Windows: `pyinstaller` hoặc script `run.bat` (tạo venv và mở UI).

**Mốc M4:** người không biết code dùng được trọn quy trình.

## Giai đoạn 5: Nâng cao (tuỳ chọn, xếp theo giá trị)
1. Generator v2 linear/LS + Eulerian path (03 §5), benchmark với greedy.
2. Tay 3D render từ Blender (sprite sheet nhiều góc), Level 3.
3. Pin sides (2N móc) cho hình học quấn chỉ chính xác.
4. Nhiều màu chỉ (CMYK/palette, xen kẽ lớp) theo hướng multicolor của Hachnochi.
5. Khung vuông/elip; hoa văn hình học (Mandala/Spirograph) sinh theo quy luật toán học (không cần ảnh); chữ/biểu tượng tối giản.
6. Port Simulator sang web (Canvas/WebGL + WebCodecs) để chia sẻ online.

## Rủi ro và cách giảm thiểu
| Rủi ro | Giảm thiểu |
|---|---|
| Chân dung nhìn "bẩn", không rõ mặt | Importance map, tiền xử lý xoá nền, tune α và số dây; benchmark có ảnh so sánh |
| Video cuối khác preview | Dùng chung mô hình tối màu + test MSE tự động |
| Tay trông giả, "dán" lên | Bóng mềm, motion blur, ánh sáng sprite cùng hướng với cảnh; ưu tiên tự chụp tay thật cùng điều kiện ánh sáng |
| Render chậm | Cache lớp tĩnh, vẽ tích luỹ, chế độ preview, đo profile (`py-spy`) |
| License code tham khảo (AGPL) | Chỉ học ý tưởng từ bài viết, tự cài đặt lại; ghi nguồn trong README |
| Quyền ảnh/chân dung | Chỉ dùng ảnh có quyền; ghi chú trong UI |
