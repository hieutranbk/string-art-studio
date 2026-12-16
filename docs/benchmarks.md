# Benchmarks

Ghi kết quả mỗi lần chạy `/bench` (mới nhất ở trên). Máy: _(điền CPU/RAM)_

| Ngày | Commit | Config | Ảnh | Đinh | Dây | Thời gian (s) | MSE | SSIM | Chỉ (m) | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-10 | (task 1.7) | default.yaml, CLI | astronaut, crop giữa | 200 | 4000 | 0,67 | 0,0501 | 0,390 | 1561 | `stringart generate` toàn bộ: 6,0 s lần đầu (import + nạp cache numba), ~2,8 s các lần sau |
| 2026-12-10 | (task 1.7) | default.yaml `--pins 240 --max-lines 4500 --crop 110,0,300` | astronaut, crop mặt | 240 | 4268 | 0,81 | 0,0285 | 0,499 | 1549 | dừng no_gain |
| 2026-12-10 | (task 1.6) | default.yaml | astronaut, crop mặt (110,0,300) | 200 | 4000 | 0,48 | 0,0315 | 0,477 | 1493 | export (JSON/TXT/preview 2048/compare) 0,84 s |
| 2026-12-10 | (task 1.6) | default.yaml | astronaut, crop giữa | 200 | 4000 | 0,66 | 0,0501 | 0,390 | 1561 | mặt nhỏ, nền nhiều chi tiết |

## Micro-benchmarks

Máy: Intel Core i7/i9 thế hệ 13–14 (Raptor Lake, family 6 model 183), 20 luồng, Windows 11, numba 0.68.1.

| Ngày | Commit | Hạng mục | Kết quả | Ghi chú |
|---|---|---|---|---|
| 2026-12-10 | (task 2.7) | `stringart render` + camera (intro 2,5×, rung tay, push-in) + vignette/grain/warmth | topdown dọc 24 s: 19,7 s (37 fps); horizontal 30 s: 25,9 s (35 fps) | warpAffine + hậu kỳ ~16 ms/frame; ảnh tĩnh ×2,5 cho intro dựng 1 lần |
| 2026-12-10 | (task 2.6) | `stringart render` topdown dọc 24 s, bật tiếp tuyến + jitter + rung | 720 frame trong 8,2 s (88 fps; tắt: 91 fps) | frame cuối vs preview: MSE pixel 1,4e-2, MSE sau blur σ=3: 3,3e-4 |
| 2026-12-10 | (task 2.5) | `stringart render` Tesla 300 đinh / 5500 dây | minimal_bg 1920×1080 24 s: 7,4–7,8 s (93–97 fps); topdown dọc 24 s: 7,9 s; horizontal 30 s: 9,9 s; `--preview` 540×960@15: 1,2 s; minimal 60 dây/s (111 s video): 36 s | thời lượng file đúng 24,00 s / 720 frame; 0 frame đứng hình trong pha vẽ |
| 2026-12-10 | (task 2.4) | `build_timeline` 5500 dây, 24 s, ramp | 3,3 ms; video 720 frame (24,00 s) render + encode 7,5 s (96 fps) | cruise 412 dây/s; 25/50/75/100% dây lúc 10,5/13,9/17,2/21,0 s; mặt nhận ra ~40% thời lượng |
| 2026-12-10 | (task 2.3) | `ThreadCanvas` Tesla 300 đinh / 5500 dây, R=600 | frame cuối vs preview cùng kích thước: **MSE 1,9e-5** (yêu cầu < 1e-3); video 6 s: 109 fps (1080×1920), 89 fps (1920×1080); commit 0,6 ms/frame, ghép 5–7 ms/frame | ghép numpy ban đầu 76 ms/frame (12 fps) → kernel numba song song |
| 2026-12-10 | (task 2.2+) | `procedural_wood` 6 kiểu, 1080×1920 | 95–130 ms mỗi kiểu | rustic_barn chậm nhất (thêm nhiễu hạt) |
| 2026-12-10 | (task 2.2) | `render_static_layers` (nền + bóng + khung + vành số + đinh) | topdown_wood_vertical 1080×1920, 300 đinh: 290 ms (vân gỗ thủ tục); minimal_bg 1920×1080: 200 ms; lấy từ cache ~0,1 ms | render một lần mỗi video |
| 2026-12-10 | (task 2.1) | `VideoEncoder` 1080×1920, libx264 veryfast CRF 19, BT.709 | màu đơn 3 s: 0,65 s (138 fps), 9 KB; dây vẽ dần 90 frame: 0,64 s (140 fps), 4 MB | ffmpeg 9.0.2 (imageio-ffmpeg); mục tiêu cả pipeline ≥ 15 fps |
| 2026-12-10 | (task 1.3) | `chord` Xiaolin Wu, N=200 R=600 | **0,74 µs/dây** (mục tiêu < 5 µs) | trung bình ~20k cặp ngẫu nhiên, gọi trong njit; `pytest -m slow tests/test_lines.py` |
| 2026-12-10 | (task 1.3) | `chord`, N=300 R=800 / N=400 R=1000 | 0,95 / 1,16 µs/dây | |
| 2026-12-10 | (task 1.3) | `build_line_cache` CSR | N=200 R=600: 0,05 s, 69 MB; N=300 R=600: 0,13 s, 155 MB; N=300 R=800: 0,18 s, 207 MB | ~690 px/dây ở R=600 |
| 2026-12-10 | (task 1.4) | `preprocess` astronaut 512² → R=600, CLAHE | 28 ms | d trung bình trong vòng tròn = 0,70 |
| 2026-12-10 | (task 1.5) | `solve_greedy` astronaut, N=200, 4000 dây, R=600, lw=46, sum | **0,47 s** (mục tiêu ≤ 10 s; sau JIT warm-up) | sai số có trọng số −92,7%; tương quan sau blur σ=3 với target = 0,88 |

## Task 1.8: importance vùng mặt và hai pha (2026-12-10)

astronaut, default.yaml (N=200, 4000 dây, R=600, lw=46). Mọi biến thể đánh giá trên cùng target trọng số đều; `face SSIM` = SSIM trong khung mặt phát hiện được. Thời gian mỗi lần ~0,5 s.

| Crop | Biến thể | face SSIM | SSIM | MSE |
|---|---|---|---|---|
| giữa (mặt nhỏ, khung 114 px) | A sum, không trọng số mặt | 0,4436 | 0,3899 | 0,0501 |
| giữa | B sum, mặt s=2 | **0,4976** (+0,054) | 0,3909 | 0,0502 |
| giữa | C two_phase, không trọng số mặt | 0,4321 | 0,3903 | 0,0521 |
| giữa | D two_phase, mặt s=2 | 0,4989 | 0,3917 | 0,0521 |
| giữa | E sum, mặt s=4 | **0,5109** (+0,067) | 0,3899 | 0,0503 |
| giữa | F two_phase, mặt s=4 | 0,5082 | 0,3892 | 0,0524 |
| mặt (110,0,300), khung 185 px | A sum, không trọng số mặt | 0,4841 | 0,4768 | 0,0315 |
| mặt | B sum, mặt s=2 | **0,5057** (+0,022) | 0,4787 | 0,0315 |
| mặt | C two_phase, không trọng số mặt | 0,4866 | 0,4779 | 0,0312 |
| mặt | D two_phase, mặt s=2 | 0,5066 | 0,4795 | 0,0313 |
| mặt | E sum, mặt s=4 | **0,5113** (+0,027) | 0,4790 | 0,0315 |
| mặt | F two_phase, mặt s=4 | 0,5096 | 0,4792 | 0,0314 |

Kết luận: trọng số vùng mặt tăng SSIM vùng mặt rõ rệt mà không làm giảm SSIM toàn ảnh; hai pha gần như không tác dụng. Ảnh: `outputs/face_importance/*_grid.png`.

## Task 1.9: preset chân dung (2026-12-10)

Bộ ảnh: 7 ảnh trong `tests/data/` (Albert_Einstein, astronaut, Isaac_Newton, Leonhard_Euler, michael_jackson, Taylor_Swift, Tesla), auto face-crop, R=600. Điểm = trung bình theo ảnh của (SSIM + face SSIM)/2 (SSIM nếu không thấy mặt; Taylor_Swift không phát hiện được mặt), đánh giá trên target trọng số đều. Tìm theo toạ độ, 2 vòng (`scripts/tune_presets.py`, log: `outputs/tune/report_*.json`).

| Preset | line_weight | max_lines | min_distance | importance | Điểm | SSIM TB | Điểm khi dùng default.yaml (chỉ đổi N, max_lines) | Chỉ TB (min–max), m | Thời gian/ảnh (s) |
|---|---|---|---|---|---|---|---|---|---|
| portrait_200 | 40 | 4500 | 15 | 4.0 | **0.4863** | 0.4538 | 0.4724 | 1830 (1712–1899) | 0.94 |
| portrait_240 | 40 | 5000 | 18 | 4.0 | **0.5151** | 0.4815 | 0.4989 | 1985 (1847–2080) | 1.43 |
| portrait_300 | 32 | 5500 | 22 | 6.0 | **0.5454** | 0.5079 | 0.5224 | 2290 (2129–2366) | 1.79 |
| portrait_360 | 40 | 6000 | 27 | 6.0 | **0.5629** | 0.5382 | 0.5452 | 2281 (1940–2442) | 2.18 |
| portrait_400 | 32 | 6500 | 30 | 6.0 | **0.5805** | 0.5531 | 0.5590 | 2606 (2434–2729) | 2.63 |

Từng ảnh (preset portrait_300): Albert_Einstein 0.501, astronaut 0.562, Isaac_Newton 0.579, Leonhard_Euler 0.617, michael_jackson 0.474, Taylor_Swift 0.464, Tesla 0.622

Nhận xét: `line_weight` tối ưu ở 32–40 (thấp hơn mặc định 46). `max_lines` luôn chọn **cận trên** khoảng tìm (giới hạn có chủ ý theo docs/03 §4.6 vì độ dài chỉ và thời gian làm tay); thêm dây vẫn tăng điểm. `importance_strength` chạm cận trên 6 với N ≥ 300. `min_distance` gần như không ảnh hưởng (±0,002).
Cột 'Chỉ': độ dài chỉ thực tế trên 7 ảnh, khung 500 mm (greedy ưu tiên dây dài, trung bình ≈ 0,8·D mỗi dây).

## Task 3.2: đặt tay (2026-12-10)

Demo `outputs/hands/placement_demo.mp4`, preset `topdown_wood_vertical` (1080×1920, 30 fps), chuỗi Tesla 300 đinh. Đầu ngón tay đi thẳng giữa các đinh (easeInOut, chưa có cử chỉ), lần lượt 12 dây ở 1 dây/s, 30 dây ở 3 dây/s, 120 dây ở 12 dây/s và 400 dây ở 40 dây/s; tổng 1289 frame.

| Chỉ số | Giá trị |
|---|---|
| Góc xoay tối đa mỗi frame | 8,0° (= giới hạn 240°/s ÷ 30 fps) |
| Lệch hướng cánh tay so với hướng vai | trung vị 2,1°, p95 14,4° (ở 40 dây/s giới hạn tốc độ xoay hãm lại, đúng ý đồ) |
| Thời gian vẽ tay mỗi frame (warp + ghép, chỉ trong vùng tay) | trung vị 2,1 ms, p95 3,8 ms |

## Task 3.3: cử chỉ đi chỉ (2026-12-10)

Demo `outputs/hands/gesture_1lps.mp4` (1080×1920) và `gesture_1lps_closeup.mp4` (cận cảnh 2,5×): 20 dây đầu của chuỗi Tesla ở 1 dây/s, 648 frame. Dây căng trong demo vẽ tạm bằng `cv2.line`.

| Chỉ số | Giá trị |
|---|---|
| Vẽ tay mỗi frame (gồm cả frame crossfade) | trung vị 2,3 ms, p95 5,1 ms (trước khi trộn bằng uint8 là p95 89 ms) |
| Thay đổi vận tốc giữa hai mẫu liên tiếp (240 Hz) | < 12% tốc độ đỉnh (test) |
| Lệch vị trí qua mọi ranh giới pha (±0,1 ms) | < 1 px (test) |

## Task 3.4: dây gắn tay, render đầy đủ (2026-12-10)

`stringart render outputs/render/Tesla.stringart.json --preset topdown_wood_vertical` (5500 dây, 1080×1920, 24 s, có camera, hậu kỳ, tay, dây căng và chỉ tự do): 720 frame trong 19,6 s, tức **37 fps**. Video: `outputs/hands/tesla_hands.mp4`.

Test bất biến (`tests/test_hand_thread.py`): ở mọi frame, đầu dây căng cách đầu ngón tay ≤ 0,5 px, và gốc dây trùng điểm rời của đinh vừa commit (sai số 1e-9).

## Task 3.5: tay ở tốc độ cao (2026-12-10)

Mô phỏng (`tests/test_hand_fast.py`, 30 fps, 1080×1920): 10 dây chậm, tăng tốc hàm mũ lên 200 dây/s trong 2 s, giữ 3 s, rồi giảm về 2 dây/s.

| Chỉ số | Trước khi chỉnh | Sau |
|---|---|---|
| Gia tốc đầu ngón tay lớn nhất (px/frame²) | 494 (lúc tăng tốc) | 24,6 (= mức cử chỉ chậm) |
| Bước lớn nhất mỗi frame ở 200 dây/s (px) | 137 | 35 |
| Bán kính lúc lướt (vành = 419 px) | n/a | 418,4–419,0 |

Render bằng CLI, chuỗi Tesla 5500 dây:

| Video | Frame | Thời gian render |
|---|---|---|
| `outputs/hands/tesla_200lps.mp4` (`--lines-per-second 200`) | 1169 | 20,7 s (57 fps) |
| `outputs/hands/tesla_hands.mp4` (preset ramp, 24 s) | 720 | 14,0 s (52 fps) |

## Task 3.6: bóng tay, vẽ tay sau camera (2026-12-10)

| Chỉ số | Giá trị |
|---|---|
| Render preset `topdown_wood_vertical`, Tesla 5500 dây, 720 frame | 16,9 s (**43 fps**; 52 fps trước khi có bóng) |
| Độ nét vùng tay khi zoom 2,5× (phương sai Laplacian, sprite mức 1 so với mức 0) | > 1,3× (test) |
| Độ dịch tâm bóng so với offset yêu cầu (mask tổng hợp) | < 1 px (test) |

Ảnh: `outputs/hands/intro_zoom_hand.png` (intro zoom 2,5×), `outputs/hands/shadow_closeup.png`.

## Task 3.7: mở đầu thắt nút, kết thúc rút tay (2026-12-10)

Preset `topdown_wood_vertical`, Tesla 5500 dây, 24 s:
- Khung sạch tay từ khoảng 21,8 s, tức 2,2 s cuối (test: ≥ `CLEAN_HOLD_S` = 2 s).
- Render 720 frame trong 28,0 s (26 fps). Cùng lúc đó, đo lại commit của task 3.6 cũng chỉ được 22 fps (trước đây ghi 43 fps), nên chênh lệch là do tải máy chứ không phải do code mới. Ở cùng điều kiện, bản này nhanh ngang hoặc hơn.
- Bản có tay thứ hai (`outputs/hands/tesla_support.mp4`): 25 fps.

Ảnh: `outputs/hands/intro_frames.png`, `outro_frames.png`, `support_frames.png`.

### Rà soát 3.4–3.7 (2026-12-10)

Đã sửa 9 lỗi và 7 chỗ lệch spec do review tìm ra (chi tiết ở docs/04 §5.1 "Bổ sung khi rà soát"). Thêm 6 test hồi quy. Hiện tại: 248 test nhanh + 12 test slow, không còn cảnh báo. Render lại preset `topdown_wood_vertical` với Tesla: 720 frame trong 27,2 s (26 fps, máy đang tải như lần đo 3.7). Ảnh: `outputs/hands/review_frames.png`.

## Task 3.8: overlay (2026-12-10)

| Chỉ số | Giá trị |
|---|---|
| `Overlay.apply` ở 1080×1920, bật cả 4 thành phần | trung vị 3,4 ms, p95 5,5 ms mỗi frame |
| Render preset + overlay, Tesla 5500 dây, 720 frame | 29,2 s (25 fps, máy đang tải như lần đo 3.7) |

Video: `outputs/hands/tesla_overlay.mp4`. Ảnh: `outputs/hands/overlay_frames.png`.

## Task 3.9: preset có tay, nhịp và "hook" (2026-12-10)

Chuỗi: Albert_Einstein, `portrait_200` (200 đinh, 4500 dây). Mốc "nhận ra được" (docs/04 §11) là khi tương quan Pearson giữa ảnh đang đan và ảnh hoàn chỉnh (sRGB, blur σ = 3) đạt 0,5 / 0,7 / 0,9.

| Nhịp `ramp` | Tương quan 0,5 | 0,7 | 0,9 |
|---|---|---|---|
| cũ (`accel_portion` 0,15, cruise đều), 24 s | 11,0 s (46%) | 13,4 s (56%) | 16,5 s (69%) |
| `cruise_slowdown` 0,5 | 10,1 s (42%) | 12,2 s (51%) | 15,5 s (64%) |
| `cruise_slowdown` 0,35 | 9,7 s (40%) | 11,7 s (49%) | 14,9 s (62%) |
| **preset: `accel_portion` 0,10 + `cruise_slowdown` 0,3**, 24 s | **8,9 s (37%)** | 10,9 s (46%) | 14,4 s (60%) |
| như trên, `horizontal_wood` 30 s | 10,3 s (34%) | 13,1 s (44%) | 17,9 s (60%) |
| như trên, Tesla 300 đinh, 24 s | 7,7 s (32%) | 10,0 s (42%) | 14,1 s (59%) |

Render (Einstein, 4500 dây):

| Preset | Frame | Thời gian | fps |
|---|---|---|---|
| `topdown_wood_vertical` | 720 | 20,4 s | 35 |
| `topdown_wood_landscape` | 720 | 16,9 s | 43 |
| `horizontal_wood` | 900 | 18,4 s | 49 |

Video: `outputs/presets/einstein_<preset>.mp4`. Bảng frame: `outputs/presets/sheet_<preset>.png`.

## Task 3.10: tay kiểu timelapse, nhịp mỏi tay (2026-12-10)

Vị trí đầu ngón tay theo frame (`tests/test_hand_timelapse.py`, 120 dây × 0,11 s, 30 fps, 200 đinh):

| `fast_mode` | Frame có tay trong 0,6 / 0,8 / 0,9 R | Bước nhảy trung vị giữa 2 frame |
|---|---|---|
| `sweep` (lướt vành, cũ) | 0% / 0% / 0% | 27 px |
| `timelapse` | 9% / 16% / 24% | 143 px |

Mốc "hook" (Einstein 200 đinh) với `fatigue` của preset: `topdown_wood_vertical` 8,8 s (37%), `horizontal_wood` 10,1 s (34%), không đổi so với task 3.9.

Render Isaac_Newton (400 đinh, 6500 dây, `realtime` 0,2 s/dây, `fatigue` amount 0,25 / jitter 0,15 / tiring 0,15 / nghỉ mỗi ~300 dây): 1305 s video.

## Task 4.1: UI Gradio (2026-12-10)

Chạy `python -m stringart ui`, điều khiển qua `gradio_client` (Tesla.jpeg, `portrait_200`, 4500 dây, crop theo khuôn mặt):

| Bước | Thời gian |
|---|---|
| Dựng app (`build_app`) | 3,3 s |
| Sinh thứ tự, kể cả 18 lần vẽ preview 480 px | 6,6 s (greedy 1,4 s) |
| Render xem nhanh `topdown_wood_vertical` 24 s (540×960, 15 fps, 360 frame) | 7 s (69 fps) |

Ảnh: `outputs/ui_check/` (`live_*.webp`: preview đang sinh; `ui_preview.mp4`).

Phản hồi task 4.1 (crop thủ công bằng chuột, tốc độ theo từng đoạn): kiểm tra trên Chrome headless.
- Tesla.jpeg (940×1260): lăn chuột 3 nấc quanh khuôn mặt + kéo 60 px → crop `[260, 345, 319]` được generator dùng. Ảnh: `outputs/ui_check/editor_steps.png`.
- Từng đoạn 25% × 0,1 s / 25% × 0,05 s / 2% × 1 s / còn lại 0,01 s, 4500 dây: video 285 s (khớp tính tay). Ảnh: `outputs/ui_check/ui_segments.png`.

## Số đinh 600–1000 (2026-12-10)

> Từ 2026-12-14 số đinh tối đa là 600 (`config.MAX_PINS`). Các dòng 800 / 1000 đinh dưới đây chỉ còn là số liệu lịch sử, không còn được hỗ trợ hay test.

Greedy, `resolution` 600 trừ khi ghi khác; 3 ảnh Tesla / Albert_Einstein / Taylor_Swift; tham số theo `recommended_generator_params` (03 §4.5.1).

| Số đinh | max_lines | line_weight | min_distance | R | SSIM (Tesla / Einstein / Swift) | TB | Thời gian / ảnh |
|---|---|---|---|---|---|---|---|
| 400 | 6500 | 32 | 30 | 600 | 0,640 / 0,506 / 0,496 | 0,547 | 4–5 s |
| 600 | 8500 | 28 | 45 | 600 | 0,680 / 0,548 / 0,531 | 0,586 | 7 s |
| 600 | 8500 | 28 | 45 | 800 | 0,621 / 0,474 / 0,491 | 0,529 | 10–11 s |
| 800 | 10500 | 26 | 60 | 600 | 0,689 / 0,577 / 0,545 | 0,604 | 8–10 s |
| 800 | 10500 | 26 | 60 | 800 | 0,654 / 0,504 / 0,517 | 0,558 | 14–15 s |
| 1000 | 12500 | 24 | 75 | 600 | 0,695 / 0,587 / 0,558 | 0,613 | 10–12 s |
| 1000 | 12500 | 20 | 75 | 600 | 0,708 / 0,573 / 0,548 | 0,610 | 6–12 s |
| 1000 | 12500 | 24 | 75 | 1000 | 0,608 / 0,477 / 0,503 | 0,529 | 27–31 s |

Video 1000 đinh: `outputs/pins_exp/tesla_1000.mp4` (đầu đinh ~1 px, nhãn mỗi 20 đinh).

## Task 5.1: ma trận dây miền log (2026-12-14)

`generator/linear.py`, preset portrait (600 px, `min_distance` của preset), máy dev Windows; lần gọi đầu (nạp cache numba) 0,23 s.

| Số đinh | Dây ứng viên | Phần tử ≠ 0 | Ma trận | Ước lượng | Bộ nhớ đỉnh khi dựng | Thời gian dựng |
|---|---|---|---|---|---|---|
| 200 | 17.100 | 13,4 M | 102 MB | 102 MB | 103 MB | 0,44 s |
| 300 | 38.550 | 30,1 M | 230 MB | 230 MB | 232 MB | 1,00 s |
| 400 | 68.200 | 53,5 M | 409 MB | 409 MB | 411 MB | 2,54 s |
| 600 (`min_distance` 45) | 153.300 | | | 919 MB | | |

Độ khớp với mô hình renderer: `exp(−A'x)` so với `render_brightness` trên `outputs/presets/default/Tesla.stringart.json` (200 đinh, 4000 dây): sai lệch tối đa 1,4e-8 (ngưỡng nghiệm thu 1e-6).

## Task 5.2: giải nới lỏng FISTA (2026-12-14)

`solve_relaxed` (FISTA có restart đơn điệu, `max_iter` 300, `tol` 1e-6) so với `lsmr_baseline` (LSMR 500 vòng, cắt về [0, 1]). Preset portrait, 600 px, importance map của preprocess. "f" là lỗi bình phương có trọng số trong miền log (giá trị đầu là f tại x = 0).

| Ảnh, số đinh | Dây ứng viên | FISTA: vòng / thời gian | f: đầu → FISTA | f LSMR đã cắt (thời gian) | FISTA / LSMR | Σx (max_lines) | Dây có 0 < x < 1 |
|---|---|---|---|---|---|---|---|
| Tesla, 200 | 17.100 | 89 / 4,6 s | 1.721.988 → 316.574 | 336.173 (3,4 s) | 0,942 | 6321 (4500) | 31% |
| Einstein, 200 | 17.100 | 80 / 4,5 s | 2.255.701 → 445.052 | 492.520 (3,6 s) | 0,904 | 8207 (4500) | 18% |
| Tesla, 400 | 68.200 | 238 / 18,7 s | 2.232.512 → 221.676 | 1.036.219 (87 s) | 0,214 | 8485 (6500) | 24% |
| Tesla, 600 | 153.300 | 300 (chạm giới hạn) / 31,2 s | 2.232.512 → 190.216 | 4.991.548 (137 s) | 0,038 | 9842 (8500) | 18% |

- Lịch sử f giảm đơn điệu ở cả 4 lần chạy, 0 lần restart.
- Một vòng (200 đinh) khoảng 50 ms: `A'x` 25 ms, `A'ᵀr` 6 ms.
- Ảnh: `outputs/linear/<ảnh>_compare.png` (đích | nghiệm FISTA | LSMR đã cắt, độ sáng `exp(−A'x)` với x liên tục).

## Task 5.3: tinh chỉnh cục bộ trên output greedy v1 (2026-12-14)

Greedy v1 (preset portrait, 600 px) rồi `refine_sequence` với config mặc định (`max_rounds` 20, `time_budget_s` 60, `swap_candidates` 2000, `swap_pool` 64), ngân sách = số dây của greedy. Lỗi = `Σ w (d − D)²` (hàm mục tiêu của greedy). SSIM / MSE từ `compute_metrics` (đã làm mờ, sRGB). Cột cuối: số dây thêm / bỏ / đổi.

| Ảnh | Đinh | Dây | Lỗi trước → sau | SSIM | SSIM mặt | MSE | Greedy (s) | Ma trận + refine (s) | +/−/đổi |
|---|---|---|---|---|---|---|---|---|---|
| Albert_Einstein | 200 | 4500 | 22436 → 22216 (−1,0%) | 0,402 → 0,403 | 0,477 → 0,481 | 0,0417 → 0,0416 | 0,7 | 0,1 + 11,2 (20 vòng) | 0/0/755 |
| Isaac_Newton | 200 | 4500 | 22891 → 22629 (−1,1%) | 0,483 → 0,485 | 0,532 → 0,538 | 0,0439 → 0,0435 | 1,1 | 0,1 + 12,9 (20 vòng) | 0/0/1060 |
| Leonhard_Euler | 200 | 4500 | 19407 → 19123 (−1,5%) | 0,499 → 0,508 | 0,608 → 0,630 | 0,0377 → 0,0374 | 1,1 | 0,1 + 12,8 (20 vòng) | 0/0/1019 |
| SingleFace…_3 | 200 | 4500 | 11409 → 11277 (−1,2%) | 0,451 → 0,452 | – | 0,0350 → 0,0348 | 1,1 | 0,1 + 9,4 (16 vòng, hội tụ) | 5/5/802 |
| Taylor_Swift | 200 | 4500 | 10789 → 10652 (−1,3%) | 0,419 → 0,428 | – | 0,0538 → 0,0537 | 1,1 | 0,1 + 12,3 (20 vòng) | 0/0/1043 |
| Tesla | 200 | 4500 | 16689 → 16364 (−1,9%) | 0,526 → 0,533 | 0,607 → 0,621 | 0,0243 → 0,0241 | 1,1 | 0,1 + 12,7 (20 vòng) | 5/5/951 |
| astronaut | 200 | 4446 → 4346 | 22088 → 21560 (−2,4%) | 0,463 → 0,465 | 0,522 → 0,526 | 0,0365 → 0,0368 | 1,1 | 0,1 + 1,0 (15 vòng, hội tụ) | 365/465/1 |
| michael_jackson | 200 | 4500 | 31521 → 31070 (−1,4%) | 0,385 → 0,391 | 0,468 → 0,481 | 0,0812 → 0,0808 | 1,1 | 0,1 + 12,7 (20 vòng) | 0/0/880 |
| Tesla | 400 | 6500 | 14053 → 12908 (−8,1%) | 0,640 → 0,649 | 0,682 → 0,701 | 0,0156 → 0,0156 | 2,6 | 0,3 + 16,1 (20 vòng) | 106/106/1867 |
| Albert_Einstein | 400 | 6500 | 20269 → 19500 (−3,8%) | 0,506 → 0,507 | 0,556 → 0,560 | 0,0288 → 0,0290 | 2,6 | 0,4 + 16,5 (20 vòng) | 56/56/1635 |
| astronaut | 400 | 5975 → 5871 | 21334 → 20001 (−6,2%) | 0,559 → 0,567 | 0,610 → 0,624 | 0,0279 → 0,0282 | 2,4 | 0,3 + 5,6 (20 vòng) | 1384/1488/4 |

- Lỗi giảm ở mọi ảnh (giảm đơn điệu theo vòng); 400 đinh được lợi nhiều hơn vì greedy bị ràng buộc đường đi liên tục nhiều hơn.
- astronaut: greedy dừng sớm do `patience`, nên refine còn chỗ để thêm / bỏ dây; kết quả ít dây hơn.
- MSE đã làm mờ có lúc tăng nhẹ (≤ 0,0003): hàm mục tiêu là lỗi không làm mờ.
- Phần lớn ảnh chưa hội tụ sau 20 vòng; mỗi vòng sau giảm lỗi ít dần (Tesla 200: vòng 1 −1,1%, vòng 20 −0,004%).
- Pipeline v2 thử trên Tesla 200 (FISTA → `binarize` → `refine`): nhị phân hoá thuần lỗi 28.003 (SSIM 0,523), sau refine 16.376 (SSIM 0,534, mặt 0,622), ngang greedy + refine. So sánh đầy đủ ở 5.5.
- Ảnh: `outputs/refine/<ảnh>_target_greedy_refined.png` (đích | greedy | greedy + refine), Tesla và Einstein.

## Task 5.4: một sợi liên tục bằng dây cầu nối + Hierholzer (2026-12-14)

Greedy v1 → `refine_sequence` (mặc định) → `euler_path`; hai dòng cuối là pipeline v2 (FISTA → `binarize` → `refine`). "Trước" = tập dây sau refine (chưa đi được một sợi), "sau" = chuỗi đinh cuối (render bằng `render_brightness`). Chặn trên của nghiệm thu: cầu nối ≤ đinh lẻ / 2 + thành phần.

| Ảnh | Đinh | Nguồn | Dây | Đinh lẻ | Thành phần | Cầu nối | Lỗi trước → sau | SSIM trước → sau | SSIM mặt | Thời gian (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Albert_Einstein | 200 | greedy | 4500 | 110 | 1 | 54 | 22216 → 21936 (−1,26%) | 0,4031 → 0,4042 | 0,481 → 0,482 | 0,16 |
| Isaac_Newton | 200 | greedy | 4500 | 94 | 1 | 46 | 22629 → 22106 (−2,31%) | 0,4852 → 0,4869 | 0,538 → 0,542 | 0,14 |
| Leonhard_Euler | 200 | greedy | 4500 | 106 | 1 | 52 | 19123 → 18637 (−2,54%) | 0,5078 → 0,5088 | 0,630 → 0,632 | 0,14 |
| SingleFace…_3 | 200 | greedy | 4500 | 106 | 1 | 52 | 11277 → 11181 (−0,85%) | 0,4523 → 0,4533 | – | 0,17 |
| Taylor_Swift | 200 | greedy | 4500 | 100 | 1 | 49 | 10652 → 10509 (−1,35%) | 0,4275 → 0,4285 | – | 0,17 |
| Tesla | 200 | greedy | 4500 | 102 | 1 | 50 | 16364 → 16080 (−1,74%) | 0,5328 → 0,5327 | 0,621 → 0,622 | 0,14 |
| astronaut | 200 | greedy | 4346 | 94 | 1 | 46 | 21560 → 21466 (−0,44%) | 0,4650 → 0,4651 | 0,526 → 0,530 | 0,12 |
| michael_jackson | 200 | greedy | 4500 | 100 | 1 | 49 | 31070 → 30487 (−1,88%) | 0,3911 → 0,3917 | 0,481 → 0,484 | 0,15 |
| Tesla | 400 | greedy | 6500 | 192 | 1 | 95 | 12908 → 12788 (−0,93%) | 0,6489 → 0,6501 | 0,701 → 0,702 | 0,43 |
| Albert_Einstein | 400 | greedy | 6500 | 200 | 1 | 99 | 19500 → 19358 (−0,73%) | 0,5071 → 0,5090 | 0,560 → 0,562 | 0,37 |
| astronaut | 400 | greedy | 5871 | 206 | 1 | 102 | 20001 → 20019 (+0,09%) | 0,5671 → 0,5671 | 0,624 → 0,626 | 0,41 |
| Tesla | 200 | v2 | 4500 | 100 | 1 | 49 | 16376 → 16111 (−1,62%) | 0,5337 → 0,5341 | 0,622 → 0,623 | 0,15 |
| Albert_Einstein | 200 | v2 | 4500 | 104 | 1 | 51 | 22216 → 21953 (−1,18%) | 0,4032 → 0,4040 | 0,479 → 0,481 | 0,07 |

- Mọi lần chạy nằm trong chặn trên. Bản đầu (chưa có 2-opt) phải đi vòng qua đinh trung gian ở Tesla 400 (98 cầu nối > 97): 4 đinh lẻ cuối nằm trong `min_distance` của nhau. Sau 2-opt còn 95.
- Cầu nối là dây thêm (≈ 1–1,5% số dây), chọn theo Δlỗi, nên thường giảm lỗi khi ngân sách dây đang là giới hạn. ΔSSIM do cầu nối trong khoảng −0,0001…+0,0019: không làm hỏng ảnh.
- Mọi chuỗi đã kiểm tra: `render_brightness(chuỗi)` khớp `exp(−A'x)` (sai số < 1e-6).
- Ảnh: `outputs/euler/Tesla_{greedy,linear}_refine_euler.png` (chuỗi cuối, 200 đinh).

## Task 5.5: greedy vs greedy + refine vs v2, cùng số dây (2026-12-14)

Preset portrait (600 px), 8 ảnh trong `tests/data`. v2 (`algorithm: linear`) chạy trước; greedy và greedy + refine chạy lại với `max_lines` = số dây thực của v2 (vì vậy số dây gần như bằng nhau). Thời gian gồm dựng ma trận; greedy + refine gồm cả greedy. Mỗi ô: SSIM / SSIM mặt / MSE.

| Ảnh | Đinh | Dây (g / g+r / v2) | Greedy | Greedy + refine | v2 (linear) | Thời gian g / g+r / v2 (s) | Cầu nối v2 |
|---|---|---|---|---|---|---|---|
| Albert_Einstein | 200 | 4500 / 4497 / 4500 | 0,402 / 0,477 / 0,0417 | 0,404 / 0,483 / 0,0414 | 0,403 / 0,480 / 0,0412 | 0,5 / 6,6 / 9,6 | 55 |
| Isaac_Newton | 200 | 4500 / 4499 / 4500 | 0,483 / 0,532 / 0,0439 | 0,486 / 0,541 / 0,0433 | 0,487 / 0,542 / 0,0431 | 0,5 / 6,9 / 10,7 | 50 |
| Leonhard_Euler | 200 | 4497 / 4496 / 4497 | 0,499 / 0,608 / 0,0377 | 0,507 / 0,628 / 0,0373 | 0,507 / 0,628 / 0,0373 | 0,5 / 6,8 / 9,7 | 47 |
| SingleFaceString… | 200 | 4500 / 4500 / 4500 | 0,451 / – / 0,0350 | 0,452 / – / 0,0344 | 0,452 / – / 0,0345 | 0,5 / 4,8 / 8,5 | 52 |
| Taylor_Swift | 200 | 4498 / 4497 / 4498 | 0,419 / – / 0,0539 | 0,427 / – / 0,0538 | 0,427 / – / 0,0536 | 0,5 / 6,5 / 8,2 | 48 |
| Tesla | 200 | 4499 / 4497 / 4499 | 0,526 / 0,607 / 0,0244 | 0,533 / 0,622 / 0,0239 | 0,533 / 0,620 / 0,0238 | 0,5 / 6,6 / 9,2 | 49 |
| astronaut | 200 | 4400 / 4396 / 4400 | 0,462 / 0,521 / 0,0367 | 0,465 / 0,531 / 0,0360 | 0,466 / 0,534 / 0,0360 | 0,5 / 1,4 / 3,7 | 49 |
| michael_jackson | 200 | 4497 / 4496 / 4497 | 0,385 / 0,468 / 0,0813 | 0,391 / 0,483 / 0,0803 | 0,392 / 0,482 / 0,0805 | 0,5 / 6,7 / 8,7 | 47 |
| Albert_Einstein | 400 | 6496 / 6492 / 6496 | 0,506 / 0,556 / 0,0288 | 0,507 / 0,562 / 0,0288 | 0,507 / 0,562 / 0,0288 | 1,1 / 9,7 / 22,3 | 96 |
| Isaac_Newton | 400 | 6500 / 6500 / 6500 | 0,601 / 0,651 / 0,0258 | 0,609 / 0,664 / 0,0255 | 0,613 / 0,667 / 0,0256 | 1,1 / 10,2 / 25,6 | 101 |
| Leonhard_Euler | 400 | 6498 / 6488 / 6498 | 0,606 / 0,709 / 0,0222 | 0,618 / 0,728 / 0,0220 | 0,613 / 0,731 / 0,0219 | 1,1 / 10,1 / 23,8 | 98 |
| SingleFaceString… | 400 | 6496 / 6493 / 6496 | 0,559 / – / 0,0253 | 0,560 / – / 0,0249 | 0,561 / – / 0,0249 | 1,2 / 9,2 / 16,4 | 96 |
| Taylor_Swift | 400 | 6500 / 6496 / 6500 | 0,496 / – / 0,0382 | 0,506 / – / 0,0384 | 0,505 / – / 0,0384 | 1,1 / 9,7 / 20,1 | 100 |
| Tesla | 400 | 6500 / 6497 / 6500 | 0,640 / 0,682 / 0,0156 | 0,648 / 0,700 / 0,0155 | 0,650 / 0,702 / 0,0155 | 1,1 / 9,7 / 19,8 | 100 |
| astronaut | 400 | 5988 / 5972 / 5988 | 0,559 / 0,610 / 0,0278 | 0,568 / 0,628 / 0,0277 | 0,566 / 0,628 / 0,0276 | 1,0 / 4,5 / 14,1 | 99 |
| michael_jackson | 400 | 6495 / 6489 / 6495 | 0,464 / 0,550 / 0,0570 | 0,472 / 0,568 / 0,0569 | 0,470 / 0,567 / 0,0567 | 1,1 / 10,0 / 20,7 | 95 |

Trung bình:

| Đinh | Thuật toán | SSIM | SSIM mặt (6 ảnh có mặt) | MSE | Thời gian (s) |
|---|---|---|---|---|---|
| 200 | Greedy | 0,4534 | 0,5354 | 0,04431 | 0,5 |
| 200 | Greedy + refine | 0,4582 | 0,5479 | 0,04380 | 5,8 |
| 200 | v2 (linear) | 0,4585 | 0,5478 | 0,04376 | 8,5 |
| 400 | Greedy | 0,5538 | 0,6264 | 0,03010 | 1,1 |
| 400 | Greedy + refine | 0,5610 | 0,6416 | 0,02996 | 9,1 |
| 400 | v2 (linear) | 0,5607 | 0,6427 | 0,02992 | 20,4 |

- Greedy + refine và v2 hơn greedy thuần ở mọi ảnh (SSIM và SSIM mặt). Giữa hai cách có refine: v2 hơn ở 7/8 ảnh 200 đinh và 4/8 ảnh 400 đinh, nhưng chênh ≤ 0,005 SSIM.
- v2 tốn thời gian chủ yếu ở giải nới lỏng (Tesla 200: FISTA 3,2 s, refine 5,7 s; 400: 11,8 s và 7,2 s).
- Cầu nối v2: 47–55 (200 đinh), 95–101 (400 đinh); bỏ thêm 0–5 dây để không vượt `max_lines`.
- **Quyết định:** mặc định greedy + refine (`refine.after_greedy: true`); v2 là lựa chọn (09 §A.4).
- Ảnh: `outputs/v2_bench/<ảnh>_<đinh>_target_greedy_greedyrefine_linear.png` (Tesla, Einstein); số liệu thô `outputs/v2_bench/results.json`.

## Task 5.7: pass relight cho sprite tay (2026-12-14)

Blender 5.3.1 EEVEE, 6 tư thế × (beauty + 5 phụ kiện), mỗi tư thế khoảng 12 s (render lại toàn bộ khoảng 1,5 phút); đóng gói và fit khoảng 19 s.

| Lớp | Shininess | Sai khác relit (hướng sáng gốc) so với beauty, trung bình /255 |
|---|---|---|
| Tay (6 tư thế) | 24 | 1,84 / 1,87 / 1,76 / 1,99 / 1,94 / 1,80 (pinch, pinch_reach, wrap_a, wrap_b, tug, rest) |
| `red_string` | 8 | 1,5 |
| `pearl_beads` | 64 | 3,1 |
| `gold_bangle` | 32 | 8,8 |
| `ring` | 32 | 10,2 |
| `silver_chain` | 32 | 27,8 |

- Nghiệm thu (< 3/255) đạt cho tay. Kim loại khớp kém vì highlight gắt trên ít pixel; đề xuất relight theo hiệu ở 5.8 (09 §B.4).
- Thử nghiệm trên pinch, cùng mô hình: Lambert thuần với normal gốc lệch 8,3/255; thêm số hạng ambient theo nz và AO còn 3,5; làm mờ normal σ = 2 px còn 1,85.
- Dung lượng `assets/hands/young_female/`: 3,4 → 8,0 MB (150 PNG), dưới mức 30–80 MB dự kiến cho cả Level 3.
- Nạp bộ sprite (`HandSpriteSet.load`): 0,12 → 0,20 s.
- Ảnh kiểm tra: `outputs/hands_v2/relight_{pinch,wrap_a,rest}.png`. Mỗi ảnh gồm beauty, relit, |sai khác| × 10, ánh sáng xoay 90° / 180°, albedo, normal, AO, độ cao.

## Task 5.8: relight tay lúc chạy (2026-12-14)

Khung 1080 × 1920 (`topdown_wood_vertical`), tay `pinch` cỡ 301 × 773 px (82 nghìn pixel có alpha), nail `classic_red` + `silver_chain` + nhẫn; 600 frame, không bóng.

| | `HandRig.draw` trung vị / trung bình |
|---|---|
| Relight tắt (ánh sáng nướng sẵn) | 1,16 / 1,22 ms |
| Relight bật, góc đổi 2°/frame | 1,58 / 1,67 ms |
| Relight bật, trượt cache mọi frame | 1,58 / 1,63 ms |

- Thêm khoảng 0,4 ms mỗi frame, kể cả trường hợp xấu nhất; kernel riêng 0,24 ms. Đạt nghiệm thu (≤ 2 ms).
- Chuẩn bị một lần: 6 tư thế mất 0,18 → 1,6 s mỗi bộ (bên tay, kiểu), cache trên bộ sprite. Bộ test nhanh 34 → 39 s.
- Hướng gradient sáng trên mu bàn tay so với hướng sáng của cảnh khi tay xoay −90…+90° (bước 30°):

  | Xoay | −90° | −60° | −30° | 0° | +30° | +60° | +90° |
  |---|---|---|---|---|---|---|---|
  | Relight | +7,8° | +1,5° | −4,4° | −1,7° | +3,7° | +2,4° | −8,6° |
  | Nướng sẵn | 243° | 273° | 303° | −27° | 3° | 33° | 63° |

  Relight đạt ±10°; ánh sáng nướng sẵn quay theo tay.
- Ảnh: `outputs/hand_relight/turns.png` (hàng trên relight, hàng dưới nướng sẵn, xoay −90…+90°).

## Task 5.9: mức với tới + chuỗi khung (2026-12-14)

Phần cánh tay kéo dài bằng lặp hàng pixel mà **thấy được trong khung**, đo trên mọi đinh (200 đinh, tư thế kéo):

| Preset | Trước (v2) | Sau (v3) |
|---|---|---|
| `topdown_wood_vertical` | 532 px | 18 px (vai dời (1340, 1900) → (1390, 1250)) |
| `topdown_wood_landscape` | 209 px | 32 px |
| `horizontal_wood` | 344 px | 14 px (vai dời (2150, 1150) → (2200, 850)) |
| `minimal_bg` | 159 px | 0 px |

- Đạt nghiệm thu (≤ 40 px).
- Với điểm vai cũ, preset dọc vẫn còn 371 px và horizontal 176 px: cánh tay thẳng (đầu ngón → vai) chỉ dài khoảng 1080–1150 px ở cỡ khung, ngắn hơn khoảng cách tới đinh xa nhất.
- Dung lượng `assets/hands/young_female/`: 8,0 → 11 MB, gồm 12 tư thế / khung, 5 mức cánh tay và map relight.
- Relight của cánh tay khớp beauty 1,7–2,3/255.
- `HandRig.draw` (1080 × 1920, relight bật, 600 frame, đinh ngẫu nhiên mỗi 0,05 s):
  - v2 (một mảnh): 2,5–3,1 ms trung vị;
  - v3 (hai lớp): 5,4–5,5 ms trung vị, tức thêm khoảng 2,5 ms cho lần warp, relight và ghép lớp cánh tay.
  - Máy đang chậm hơn khoảng 2 lần so với lúc đo task 5.8: bộ test nhanh lúc này mất 114 s cả khi chưa có thay đổi.
- Video `--preview`: 14 s, 40 đường, render ở 20 fps.
- Ảnh:
  - `outputs/hand_layers/contact_gesture.png`: 40 frame liên tiếp của một cử chỉ kéo → quấn;
  - `outputs/hand_layers/contact_full.png`: một frame mỗi 0,5 s, video 40 đường;
  - `outputs/compose_check.png`: lớp bàn tay ghép trên 3 mức cánh tay.

## Task 5.10: góc nhìn nghiêng 3/4 (2026-12-15)

Preset `tilted_wood_34` (1920 × 1080, nghiêng 35°, fov 20°), đo trên cả 200 đinh, tư thế kéo, tay phải:

| Chỉ số | Trung vị | Lớn nhất |
|---|---|---|
| Đầu ngón so với đinh | 0,00 px | 0,00 px |
| Điểm neo bàn tay (khe ngón, cổ tay) so với hình chiếu phối cảnh thật | 15,5 px | 22,3 px |
| Điểm neo cánh tay (khuỷu, vai) so với hình chiếu thật | 8,8 px | 14,1 px |
| Chỗ nối lớp bàn tay / lớp cánh tay | | 0,37 px |
| Lệch góc phương vị sprite so với hướng nhìn thật | 7,6° | 15° |

- Với fov 30° các sai số lớn hơn (bàn tay 21 / 32 px, cánh tay 13,6 / 24,5 px), nên preset dùng fov 20°.
- `ground` khớp toạ độ thế giới với anchor bộ top-down: sai số 0,005 px; tỉ lệ hai giá trị kỳ dị = cos 35° ± 0,005.
- Blender: 1212 ảnh (12 góc × (12 tư thế / khung + 5 mức cánh tay), cả pass nails / phụ kiện) trong 5,4 phút. Bộ `tilt35`: 21,6 MB (12 góc).
- `HandRig.draw` trung vị (p90): top-down landscape 2,11 ms (3,60), nghiêng 2,73 ms (6,64).
- Render cả video `tesla40` (1920 × 1080): top-down 43 fps (16,7 s), nghiêng 39 fps (18,6 s).
- Ảnh / video trong `outputs/tilt/`:
  - `tilt40.mp4` (nghiêng), `flat40.mp4` (top-down cùng bố cục);
  - `compare_topdown_vs_tilt.png`, `stills.png`;
  - `contact_full.png` (một frame mỗi 0,5 s), `contact_gesture.png` (40 frame liên tiếp, đổi góc phương vị liền mạch).

## Task 5.11: chế độ cinematic, tay Blender từng frame (2026-12-15)

`tesla40` (40 dây), preset `topdown_wood_landscape` (1920 × 1080, 30 fps), intro 2 s = 60 frame, EEVEE 32 mẫu (nails / nailtip 8 mẫu), Blender 5.3:

| Chỉ số | Giá trị |
|---|---|
| Cả intro trong Blender (không tính ~12 s nạp model) | 100 s, 1,67 s/frame |
| Frame có tay (52) | trung vị 1,81 s, nhỏ nhất 1,40 s, lớn nhất 2,31 s |
| Frame tay ngoài khung (8) | 0,6–1 s (chỉ đặt tư thế) |
| Kích thước render | trung vị 0,75 Mpx, lớn nhất 1,0 Mpx (1 px render / px output, zoom 1,0–2,5×) |
| Sai số khoảng với vai sau khi giải khuỷu | 0,00 px (độ gập 90–103°) |
| Render video có ghép | 29,8 s, 24 fps (chỉ sprite: 23,6 s, 30 fps) |

- Ước lượng plan 0,3–1 s/frame: thực tế khoảng 1,8 s vì mỗi frame có 3 lượt render.
- So với sprite (`compare_sprite_vs_cinematic.png`, frame 12 / 24 / 40 / 56, trái sprite, phải Blender):
  - cùng vị trí, hướng, cỡ tay, đầu ngón đúng đinh;
  - Blender: khuỷu gập liên tục, ánh sáng không cần relight, chi tiết da và nếp khuỷu rõ hơn.
- Chỗ chuyển frame 59 (Blender) → 60 (sprite) không thấy nhảy.
- Ảnh / video trong `outputs/cinematic/`: `cine40.mp4` (intro Blender), `sprite40.mp4`, `compare_sprite_vs_cinematic.png`.

## Nền sáng: trọng số nền + trọng số tông + chọn mặt theo độ tin cậy (2026-12-15)

Vấn đề: cùng một bức chân dung, chỉ đổi nền tối thành nền trắng, khuôn mặt mất chi tiết. Có hai nguyên nhân:
- Auto-crop chọn nhầm nếp áo của Newton nền trắng. Bộ dò mặt LBP bắt nhầm nếp áo to hơn mặt thật 5%, mà code cũ chọn mặt lớn nhất.
- Nền trắng lấn át hàm mục tiêu tuyến tính (`docs/03` §2). Greedy dừng sớm ở `no_gain` sau 2000–3400 dây và né khuôn mặt.

Cách sửa:
- `background_weight` 0,1 cho nền sáng liền vành.
- `tone_weight` 0,4.
- Xếp hạng mặt theo độ tin cậy (`detect_faces`).

Phép đo:
- Cấu hình `default.yaml` (200 đinh, 4000 dây, greedy + refine).
- Cùng crop cho cả cũ và mới. Cột "cũ" tắt cả hai trọng số. Phần crop sửa riêng, xem ghi chú dưới bảng.
- Metric tính trên target của cấu hình cũ (importance chỉ có vùng mặt), nên cũ và mới so sánh trực tiếp được.

| Ảnh | Nền | Dây cũ → mới | MSE cũ → mới | SSIM cũ → mới | face SSIM cũ → mới |
|---|---|---|---|---|---|
| Isaac_Newton.jpg | tối | 3997 → 4000 | 0,0438 → 0,0427 | 0,476 → 0,490 | 0,532 → 0,533 |
| Isaac_Newton_whitebackground.png | trắng 31% | 3331 → 4000 | 0,0413 → 0,0364 | 0,491 → 0,480 | 0,477 → **0,542** |
| Leonhard_Euler.jpg | tối | 3996 → 3995 | 0,0384 → 0,0370 | 0,491 → 0,499 | 0,606 → 0,608 |
| Leonhard_Euler_whitebackground.png | trắng 29% | 3401 → 3998 | 0,0364 → 0,0343 | 0,564 → 0,536 | 0,493 → **0,575** |
| Taylor_Swift_2.png | trắng 33% | 2421 → 3648 | 0,0407 → 0,0415 | 0,532 → 0,503 | 0,487 → **0,536** |
| Taylor_Swift_3.png | trắng 39% | 1989 → 2956 | 0,0366 → 0,0376 | 0,609 → 0,555 | 0,433 → **0,520** |
| Taylor_Swift_2.jpg | sáng 16% | 3865 → 3998 | 0,0277 → 0,0242 | 0,522 → 0,522 | 0,522 → 0,564 |
| astronaut.png | sáng 32% | 3882 → 4000 | 0,0348 → 0,0308 | 0,455 → 0,454 | 0,522 → 0,530 |
| Tesla.jpeg | sáng 21% | 4000 → 3997 | 0,0226 → 0,0199 | 0,517 → 0,519 | 0,604 → 0,615 |
| Albert_Einstein.jpg | tối | 3994 → 3997 | 0,0414 → 0,0386 | 0,400 → 0,399 | 0,466 → 0,475 |
| michael_jackson.jpg | tối | 3999 → 3998 | 0,0783 → 0,0763 | 0,387 → 0,380 | 0,476 → 0,460 |
| Thomas_Edison.jpeg | tối | 3997 → 3999 | 0,0721 → 0,0705 | 0,439 → 0,443 | 0,573 → 0,555 |

Nhận xét:
- Ảnh nền trắng có face SSIM tăng từ +0,05 đến +0,09 và dùng hết ngân sách dây.
- SSIM toàn ảnh giảm ở ảnh nền trắng, vì nền bị dây xám hoá: đây là đánh đổi có chủ ý để giữ chi tiết khuôn mặt.
- Ảnh nền tối gần như không đổi, vì nền tối không bị giảm trọng số.
- Hai ảnh nền tối (Michael Jackson, Edison) giảm face SSIM khoảng 0,017 do trọng số tông; trực quan gần như không khác.
- Crop:
  - Newton nền trắng trước đây crop `[296, 492, 664]` (vùng áo), nay `[239, 1, 632]` (mặt).
  - Với crop sai, face SSIM là `None`; sau khi sửa crop nhưng chưa thêm trọng số là 0,477; với cả hai sửa là 0,542.
- Bộ so sánh trực quan:
  - `outputs/whitebg/ab/*.png`: target | cũ | mới.
  - `outputs/whitebg/fixed/`: output CLI đầy đủ.

### PNG đã tách nền: alpha làm mask nền (2026-12-15)

Các phép đo dùng chung crop, và metric tính với importance chỉ gồm vùng mặt. Mô tả các hàng:
- `Taylor_Swift_2.png` có alpha thật (45% pixel trong suốt).
- Newton/Euler nền trắng: alpha mô phỏng từ mask nền dò được trên toàn ảnh.
- "dò nền" là heuristic `background_weight` 0,1; "alpha w" là `alpha_background_weight` = w.

| Ảnh | Không giảm nền | Dò nền 0,1 | alpha 0,1 | alpha 0,03 | alpha 0 |
|---|---|---|---|---|---|
| Taylor_Swift_2.png: face SSIM | 0,498 | 0,536 | 0,536 | 0,537 | **0,540** |
| Newton nền trắng: face SSIM | 0,503 | 0,542 | 0,541 | 0,543 | **0,545** |
| Euler nền trắng: face SSIM | 0,530 | 0,575 | 0,574 | 0,577 | **0,578** |

Nhận xét:
- Với cùng mức trọng số, mask alpha cho kết quả gần bằng mask dò được. Trên 3 ảnh này, nền đồng màu nên heuristic đã dò đúng.
- Lợi ích thật của alpha nằm ở độ tin cậy. Heuristic sẽ sai với nền chuyển màu, có bóng hoặc có hoạ tiết, và với áo trắng hoặc tóc sáng chạm nền trắng.
- Vì mask chắc chắn đúng, có thể bỏ hẳn trọng số nền: alpha 0 cho face SSIM cao nhất trên cả 3 ảnh. MSE toàn ảnh tăng (0,042 → 0,053 với Taylor) chỉ vì nền xám hơn, điều đã được chấp nhận.
- Mặc định đặt `alpha_background_weight: 0`. Heuristic giữ `background_weight: 0.1` phòng trường hợp dò nhầm một phần chủ thể.
- Ảnh so sánh: `outputs/whitebg/alpha/*.png`.

### Bộ ảnh `*_background_removed.png` (2026-12-15)

Thiết lập:
- 9 ảnh đã tách nền bằng công cụ ngoài, nền trong suốt chiếm 28–67%, viền mềm 1–6%.
- A: ảnh gốc, thuật toán cũ (không trọng số nền hay tông).
- B: ảnh gốc, thuật toán hiện tại.
- C: ảnh tách nền, thuật toán hiện tại (`alpha_background_weight` 0, `tone_weight` 0,4).
- Cả ba dùng chung crop (auto-crop trên ảnh tách nền) và chung target tham chiếu.
- "SSIM nhân vật" là SSIM trung bình trong mask alpha ≥ 0,5. Đây là thước đo chính, vì nền không quan trọng.

| Ảnh | SSIM nhân vật A / B / C | face SSIM A / B / C |
|---|---|---|
| Albert_Einstein | 0,392 / 0,389 / **0,418** | 0,481 / 0,478 / **0,505** |
| astronaut | 0,395 / 0,412 / 0,411 | 0,521 / 0,529 / **0,537** |
| Isaac_Newton | 0,469 / 0,474 / **0,517** | 0,534 / 0,531 / **0,542** |
| Leonhard_Euler | 0,512 / 0,513 / **0,527** | 0,591 / 0,587 / **0,592** |
| michael_jackson | 0,326 / 0,324 / 0,326 | **0,483** / 0,469 / 0,468 |
| Taylor_Swift_2 | 0,471 / 0,483 / **0,515** | 0,512 / 0,522 / **0,540** |
| Taylor_Swift | 0,478 / 0,472 / **0,509** | (không thấy mặt) |
| Tesla | 0,457 / 0,474 / **0,482** | 0,570 / 0,576 / **0,604** |
| Thomas_Edison | 0,504 / 0,493 / **0,566** | 0,565 / 0,537 / **0,579** |

`tone_weight` trên ảnh tách nền (trung bình 9 ảnh, SSIM nhân vật / face SSIM):

| `tone_weight` | SSIM nhân vật | face SSIM |
|---|---|---|
| 0 | 0,460 | 0,535 |
| 0,2 | 0,470 | 0,542 |
| 0,4 | **0,475** | **0,543** |

Mức 0,4 vẫn tốt nhất nên giữ mặc định. Riêng Michael Jackson giảm face SSIM 0,012.

Nhận xét:
- Ảnh tách nền cải thiện vùng nhân vật ở 8/9 ảnh, trung bình +0,027, nhiều nhất là Edison +0,062 và Newton +0,048.
- Michael Jackson không đổi. Ở ảnh này, nền không phải vấn đề: tóc và áo tối chiếm phần lớn khung và hút hết dây, nên khuôn mặt nhỏ và sáng bị lấn át.

Lỗi phát hiện và sửa khi chạy bộ ảnh:
- Bộ dò mặt bỏ sót Einstein bản tách nền khi resample khác đi một chút. Đã thêm thử lại (`find_faces`). Kéo theo, `Taylor_Swift_3.png` giờ cũng tìm được mặt.
- UI làm mất alpha: Gradio mặc định `image_mode="RGB"`.

Ảnh so sánh: `outputs/removed/v1/*.png` (target | A | B | C), `outputs/removed/v2/Albert_Einstein.png` (sau khi sửa dò mặt).

### PNG đã tách nền: nền tối hay nền sáng (`alpha_background`, 2026-12-15)

Thiết lập: 9 ảnh `*_background_removed.png`, cùng crop. Metric so với target nền sáng ở cấu hình cũ, nên phần nhân vật giống nhau giữa các phương án. Các phương án:
- C: nền sáng, trọng số nền 0 (mặc định).
- D1: nền tối, trọng số 1.
- D2: nền tối, trọng số 0,3.

| Phương án | SSIM nhân vật (TB 9 ảnh) | face SSIM (TB) |
|---|---|---|
| C: sáng, w 0 | **0,475** | **0,543** |
| D1: tối, w 1 | 0,430 | 0,504 |
| D2: tối, w 0,3 | 0,449 | 0,521 |

Theo SSIM, nền sáng thắng trên cả 9 ảnh. Bằng mắt thì hai chế độ có thế mạnh khác nhau:
- Nền tối làm phần sáng của nhân vật nổi khối và tách khỏi nền: tóc bạc của Newton, trán và mặt của Edison. Với nền sáng, các vùng này hoà vào nền.
- Nền sáng giữ chi tiết đổ bóng bên trong khuôn mặt tốt hơn, và đó là điều SSIM đo được.

Quyết định:
- Giữ `light` làm mặc định.
- `dark` là tuỳ chọn, mặc định trọng số 0,3 vì tốt hơn 1.

Ảnh so sánh: `outputs/removed/dark/*.png` (target | C | D1 | D2), `outputs/removed/cli_light/`, `outputs/removed/cli_dark/` (output CLI đầy đủ).

## Vân xoáy đồng tâm: dây chạm sườn đinh (`pin_contact: tangent`, 2026-12-15)

Hiện tượng: preview 200 đinh có các vòng tròn đồng tâm phủ nửa trong khung, dày nhất quanh tâm (mũi). Đo trên Edison (PNG tách nền):
- 9,8% số dây đi trong 0,05 R quanh tâm (chọn đều ngẫu nhiên: 4,1%); 10,7% cặp dây liên tiếp cùng đi qua tâm.
- **Chỉ số vân** = phần năng lượng tần số cao (D − blur σ8, r < 0,4 R, render 1200 px) nằm trong trung bình theo góc, tức phần đồng tâm. Mốc: 200 đinh 0,059; 300 đinh 0,028 (vân gần như hết, face SSIM 0,579 → 0,613); 400 đinh 0,019.
- Không giúp: giảm trọng số / độ tối mục tiêu quanh tâm (vân phủ cả vùng mặt, chỉ số tăng), `max_lines` 3000, R = 900. Dây đậm hơn (`line_weight` 60) giảm còn 0,039 nhưng SSIM giảm 0,035.
- Cùng chuỗi Edison cũ, chỉ vẽ lại với dây chạm sườn đinh ⌀1,5 mm: 0,059 → 0,027. Vân chủ yếu do mô hình tâm đinh, khung thật không có.

So sánh trên 8 ảnh, mặc định (greedy + refine, 200 đinh, 4000 dây). "Cũ báo" = số trong `stats` trước đây (hình học tâm đinh). "Cũ thật" = cùng chuỗi đó đo bằng hình học tiếp xúc. "Mới" = `pin_contact: tangent`, đo bằng hình học tiếp xúc.

| Ảnh | Cũ báo: SSIM / mặt / vân | Cũ thật: SSIM / mặt / vân | Mới: SSIM / mặt / vân |
|---|---|---|---|
| Thomas_Edison (tách nền) | 0,535 / 0,579 / 0,059 | 0,524 / 0,528 / 0,027 | 0,525 / 0,530 / 0,027 |
| Isaac_Newton | 0,488 / 0,535 / 0,076 | 0,470 / 0,501 / 0,037 | 0,471 / 0,505 / 0,036 |
| Albert_Einstein | 0,399 / 0,475 / 0,070 | 0,386 / 0,445 / 0,031 | 0,386 / 0,441 / 0,032 |
| Leonhard_Euler (tách nền) | 0,522 / 0,572 / 0,066 | 0,508 / 0,526 / 0,032 | 0,507 / 0,527 / 0,034 |
| Tesla (tách nền) | 0,492 / 0,591 / 0,063 | 0,483 / 0,544 / 0,032 | 0,482 / 0,545 / 0,032 |
| Taylor_Swift (tách nền) | 0,477 / 0,557 / 0,076 | 0,468 / 0,510 / 0,039 | 0,467 / 0,510 / 0,039 |
| astronaut | 0,454 / 0,530 / 0,053 | 0,447 / 0,490 / 0,026 | 0,447 / 0,491 / 0,028 |
| michael_jackson | 0,380 / 0,460 / 0,077 | 0,364 / 0,423 / 0,038 | 0,367 / 0,430 / 0,039 |

- Vân giảm một nửa ở mọi ảnh (TB 0,067 → 0,033). Các vòng lớn trên mặt biến mất; còn một nút hình sao nhỏ trong ≈ 4% R quanh tâm (03 §3.1).
- SSIM / face SSIM **báo cáo** giảm (face TB 0,537 → 0,497) vì số cũ đo trên hình học không có thật. So trên cùng hình học thật, bản mới ngang hoặc nhỉnh hơn chuỗi cũ (face +0,002 TB). Greedy biết sườn đinh gần như không thêm gì vì refine + euler xếp lại dây theo mô hình tâm đinh; cái lợi chính là preview và số đo đúng với khung thật.
- Thời gian: mỗi vòng refine như cũ (đo cùng lúc: tâm đinh 12,6 s, tiếp xúc 14,4 s với 18 / 20 vòng; máy đang tải nặng hơn lần đo 6,3 s trước).
- Ảnh: `outputs/vortex/*_old_vs_new.png`, `*_old_vs_new_center.png` (preview cũ | mới), `outputs/vortex/ab/*.png` (cùng hình học thật: chuỗi cũ | mới), `outputs/vortex/Thomas_Edison_background_removed_pins.png` (200 / 300 / 400 đinh).

## Task 5.12: mô hình lọc màu nhiều kênh (2026-12-15)

Chuỗi Edison (200 đinh, 4000 dây, R = 600, r tiếp xúc 0,9 px), trung bình 5 lần:

| Hàm | Thời gian |
|---|---|
| `render_brightness` (đơn sắc) | 7,2 ms |
| `render_transmission`, 1 chỉ đen | 13,6 ms |
| `render_transmission`, 3 màu (chia chuỗi làm 3) | 14,3 ms |

- Chỉ đen: cả 3 kênh trùng từng bit với `render_brightness`; ảnh `compose_filter_rgb` trùng từng bit với `compose_rgb(..., "#000000", ...)` (cả ở 1200 px).
- Ảnh: `outputs/multicolor/filter_demo.png` (trái: chỉ đen trên nền kem, như v1; phải: cùng các dây chia cho chỉ đỏ / xanh / vàng trên nền trắng, chỉ để minh hoạ cách màu trộn trừ, chưa tối ưu theo màu).

## Task 5.13: palette tự động (2026-12-15)

`stringart palette IMAGE -k 4` (config mặc định, nền khung `#f7f5ef`, PNG đã tách nền, nền `light`):

| Ảnh | Palette (k = 4) | Lỗi dither ΔE00 |
|---|---|---|
| Thomas_Edison | black, orange, charcoal, yellow | 3,05 |
| Taylor_Swift | black, orange, skin, red | 3,41 |
| Taylor_Swift_2 | black, dark_brown, red, skin | 3,51 |
| michael_jackson | black, dark_brown, orange, navy | 4,94 |
| astronaut | black, brown, olive, gold | 3,95 |
| Tesla (ảnh gần đơn sắc) | black, charcoal, blue, grey | 1,41 |

- Thời gian (Edison): k = 3: 0,56 s; 4: 1,34 s; 5: 2,43 s (C(8, k−1) tổ hợp, mỗi tổ hợp một lần dither 192 px + CIEDE2000).
- Ảnh tổng hợp đen / đỏ / xanh dương trên nền đã tách màu xanh lá: chọn đúng {black, red, blue} (k = 3), cả khi nền `dark`; lỗi < 5.
- Nhận xét: palette bắt đúng tông chính (da, tóc, môi, áo); cam / vàng thường được chọn cho da vì dither trộn với đen ra màu da tối. Chọn lại sau khi có solver màu (5.14), lúc đó đo được ảnh sợi thật.
- Ảnh: `outputs/palette/*.palette.png` (mục tiêu | dither | dải màu).

## Task 5.14: solver nhiều màu (2026-12-15)

Palette tự động k = 4 (5.13), config mặc định (200 đinh, `line_weight` 46, R = 600, tiếp xúc sườn đinh), PNG đã tách nền (`light`). ΔE00 có trọng số importance (vùng nhân vật), SSIM trên L*:

| Ảnh | Palette | Dây | Thời gian | ΔE00 | SSIM L* | Face SSIM L* | Dây theo màu |
|---|---|---|---|---|---|---|---|
| Taylor_Swift | black / orange / skin / red | 4000 | 6,3 s | 13,97 | 0,501 | 0,561 | 2482 / 809 / 141 / 568 |
| Taylor_Swift | | 6000 (dừng 4646, no_gain) | 7,3 s | 13,43 | 0,504 | 0,568 | 2482 / 811 / 781 / 572 |
| Thomas_Edison | black / orange / charcoal / yellow | 4000 | 5,9 s | 13,34 | 0,557 | 0,545 | 2427 / 604 / 888 / 81 |
| Thomas_Edison | | 6000 | 9,0 s | 12,34 | 0,538 | 0,556 | 2715 / 1146 / 1327 / 812 |
| astronaut | black / brown / olive / gold | 4000 | 6,1 s | 18,36 | 0,442 | 0,524 | 2466 / 504 / 794 / 236 |
| astronaut | | 6000 (dừng 5884, no_gain) | 8,8 s | 15,24 | 0,431 | 0,535 | 2653 / 654 / 864 / 1713 |

Biến thể (cùng palette; `ch` = `channel_tone`):

| Ảnh | Biến thể | ΔE00 | SSIM L* | Face SSIM L* | Thời gian |
|---|---|---|---|---|---|
| Taylor_Swift | 46 / 6000, tông theo độ sáng (mặc định) | 13,43 | 0,504 | 0,568 | 9,4 s |
| | 46 / 6000, `ch` | 13,71 | 0,505 | 0,569 | 9,7 s |
| | 30 / 8000, `ch` | 14,45 | 0,531 | 0,593 | 13,8 s |
| | 20 / 10000, `ch` | 15,27 | 0,545 | 0,595 | 19,0 s |
| Thomas_Edison | 46 / 6000 (mặc định) | 12,34 | 0,538 | 0,556 | 11,8 s |
| | 46 / 6000, `ch` | 12,57 | 0,543 | 0,557 | 11,7 s |
| | 30 / 8000, `ch` | 13,28 | 0,600 | 0,592 | 15,6 s |
| | 20 / 10000, `ch` | 14,33 | 0,628 | 0,595 | 18,6 s |

- Ảnh tổng hợp (đen / đỏ / xanh, test): ΔE00 giảm đơn điệu theo số dây (0 → 25 → 50 → 100 → 200 → hết), giảm hơn một nửa.
- Nhận xét: chỉ đen chiếm 40–60% số dây (bóng, tóc, viền); màu tổng thể đúng tông (nâu da, đỏ môi nhạt) nhưng còn nhạt, mặt xám do dây đen đi xuyên qua. Dây mảnh + nhiều hơn cho cấu trúc rõ hơn hẳn (SSIM L* +0,04–0,09) nhưng nhạt màu hơn (ΔE00 +2); chọn preset ở 5.17.
- Ảnh: `outputs/multicolor/*_k4_compare.png` (mục tiêu | 4000 | 6000 dây), `outputs/multicolor/var/*.png` (mục tiêu | 4 biến thể theo thứ tự bảng), preview 1200 px `outputs/multicolor/*_k4_{4000,6000}.png`.

## Task 5.15: schema v2 (2026-12-15)

`generate tests/data/Taylor_Swift_2__background_removed.png --pins 400 --colors black,dark_brown,red,skin` (6500 dây, `line_weight` 32 theo khuyến nghị 400 đinh): 22,2 s, ΔE00 13,86, SSIM L* 0,625, face SSIM L* 0,604, chỉ dài 2697,8 m. Dây theo màu 2981 / 606 / 1540 / 1373, chia thành 16 phần (4 vòng × skin → red → dark_brown → black). JSON v2 34 KB (mỗi đường đi một dòng). Ảnh cuối dựng lại từ `threads` trùng từng bit với canvas của solver. JSON v1 cũ (`outputs/v2_cli/Tesla.stringart.json`, ghi 2026-12-14) đọc và render preview như trước.

## Task 5.16: renderer màu (2026-12-15)

File v2 Taylor_Swift_2 đã tách nền (400 đinh, 6500 dây, 4 màu), cảnh `topdown_wood_vertical` có tay:

| Thứ tự | Video | Đổi chỉ | Render |
|---|---|---|---|
| 16 phần (mặc định `multicolor.parts` 4) | 540×960, 15 fps, 24 s (`--preview`) | 15 × 0,51 s (co lại từ 3,5 s, có cảnh báo) | 18,5 s (19 fps) |
| 4 phần (mỗi màu một phần) | 540×960, 15 fps, 40 s (`--preview`) | 3 × 3,5 s | khoảng 20 s |
| 4 phần | 1080×1920, 30 fps, 40 s | 3 × 3,5 s | 41,3 s (29 fps) |

- Frame cuối so với preview màu (test tổng hợp, 3 chỉ): MSE 1e-5 trên canvas, < 1e-3 sau H.264 (`test_color_render.py`).
- 16 phần chỉ hợp với video dài: mỗi lần đổi chỉ cần khoảng 3,5 s để tay buộc, rời khung và thắt nút mới; video 24 s nên dùng ít phần hơn (preset ở 5.17).

## Task 5.17: preset màu và benchmark tổng (2026-12-15)

Chọn preset `color_400` (400 đinh, palette tự động k = 4, PNG đã tách nền):

| Ảnh | Dây × line_weight | ΔE00 | SSIM L* | Face SSIM L* | Solver |
|---|---|---|---|---|---|
| Taylor_Swift_2 | 6500 × 32 | 13,51 | 0,617 | 0,610 | 25,9 s |
| | **8000 × 26** | 13,51 | 0,638 | 0,623 | 30,7 s |
| | 10000 × 20 | 13,79 | 0,666 | 0,633 | 38,2 s |
| Thomas_Edison | 6500 × 32 | 12,38 | 0,654 | 0,614 | 23,3 s |
| | **8000 × 26** | 12,53 | 0,674 | 0,630 | 32,0 s |
| | 10000 × 20 | 12,88 | 0,703 | 0,644 | 38,0 s |
| Leonhard_Euler | 6500 × 32 | 12,86 | 0,638 | 0,683 | 23,3 s |
| | **8000 × 26** | 12,85 | 0,652 | 0,696 | 28,4 s |
| | 10000 × 20 | 13,27 | 0,675 | 0,704 | 34,4 s |

Cả ba mức đều chạy hết `max_lines`. Chọn 8000 × 26: rõ hơn mà màu không lệch thêm, chỉ khoảng 3,3 km.

Trọn quy trình CLI (`generate -c color_400.yaml --colors auto`, rồi `render --preset topdown_wood_vertical --duration 60`, 1080×1920, 30 fps, có tay):

| Ảnh | Palette | Dây theo màu | Phần màu | ΔE00 | SSIM L* | Sinh | Render 60 s |
|---|---|---|---|---|---|---|---|
| Taylor_Swift_2 | black / dark_brown / red / skin | 3863 / 795 / 1803 / 1539 | 7 | 13,51 | 0,638 | 25,2 s | 57,4 s (31 fps) |
| Thomas_Edison | black / orange / charcoal / yellow | 5257 / 893 / 1290 / 560 | 7 | 12,53 | 0,674 | 24,1 s | 54,5 s (33 fps) |
| Leonhard_Euler | black / dark_brown / navy / skin | 3950 / 1148 / 2081 / 821 | 8 | 12,85 | 0,652 | 24,2 s | 54,6 s (33 fps) |

- 7 lần đổi chỉ × 3,5 s vừa video 60 s (tối đa 40% thời gian vẽ); 8 phần thì mỗi lần co còn 3,14 s.
- UI thật (`gradio_client`, Taylor_Swift_2, `color_400`): xem trước palette 3,5 s, sinh 34 s, render preview 60 s video trong 16 s.

## Task 4.2: tờ hướng dẫn PDF (2026-12-16)

| File | Dây | Trang | Ghi PDF | Dung lượng |
|---|---|---|---|---|
| Albert_Einstein (default, 200 đinh) | 4000 | 15 | 0,27 s | 579 KB |
| Taylor_Swift_background_removed (`color_400`, 4 màu, 8 phần) | 7758 | 29 | 0,35 s | 606 KB |

Phần lớn dung lượng là ảnh preview trên bìa (JPEG 900 px). Output: `outputs/guide_4_2/`.

## Task 4.3: âm thanh (2026-12-16)

| Bước | Thời gian |
|---|---|
| `sfx_track` (4000 dây, video 24 s, 48 kHz) | 0,05 s |
| Ghép âm thanh bằng ffmpeg, chỉ tiếng móc chỉ (`-c:v copy`) | 0,7 s |
| Ghép âm thanh bằng ffmpeg, tiếng móc chỉ + nhạc nền | 0,9 s |

Preset `topdown_wood_vertical`, 4000 dây: tốc độ móc cao nhất 610 dây/s, 99,6% số lần móc vượt 14 lần/s (phần lớn video là sột soạt + tách thưa). Output: `outputs/audio_4_3/`.


## Task 4.5: `run.bat` (2026-12-16)

Clone sạch vào thư mục tạm, chạy `run.bat --no-browser --port 7871` (Windows 11, pip cache có sẵn trên máy; máy mới không có cache sẽ lâu hơn do tải ~1 GB wheel).

| Bước | Thời gian |
|---|---|
| Lần đầu: `setup.ps1 -User` (tìm Python, tạo `.venv`, `pip install -e .[ui]`) tới khi UI trả lời HTTP 200 | 140 s |
| Lần sau: `ensure_env.py` không cài gì, UI trả lời HTTP 200 | 6 s |
| `generate` portrait_200 (Einstein) trong venv mới, lần đầu (numba biên dịch + ghi cache) | 28 s |
| Cùng lệnh, lần hai (cache numba) | 18 s |
