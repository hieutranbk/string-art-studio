# 04. Đặc tả mô phỏng và xuất video (Simulator)

## 1. Mục tiêu

- Input: `*.stringart.json` + scene config + Draw Speed. Output: MP4 chân thực, sinh động, đủ hấp dẫn để đăng mạng xã hội hoặc làm video nền.
- **Khung hình cuối phải khớp `preview.png`** của Generator (cùng mô hình tối màu).
- Ba mức thực hiện, làm lần lượt:
  1. **Level 1, chỉ dây:** các dây xuất hiện dần trên khung (không tay). Đủ cho video nền tối giản.
  2. **Level 2, tay 2D sprite:** tay cầm chỉ di chuyển giữa các đinh, tay thứ hai dò tờ giấy, bóng đổ, camera.
  3. **Level 3, hoàn thiện:** tay render từ mô hình 3D (Blender), âm thanh, color grading, nhiều preset cảnh.

## 2. Các lớp cảnh (z-order, từ dưới lên)

| # | Lớp | Tĩnh/động | Mô tả |
|---|---|---|---|
| 1 | Nền bàn | tĩnh | Texture gỗ sáng (như video mẫu) hoặc vải, bê tông, nền tối; vài đốm/vết tự nhiên |
| 2 | Bóng khung | tĩnh | Bóng mềm dưới khung (blur 25px, offset 6–10px, opacity 0.3) |
| 3 | Mặt khung | tĩnh | Đĩa tròn trắng ngà `#f7f5ef`, noise nhẹ để giống ván MDF sơn |
| 4 | Vành số | tĩnh | Vành màu kem, số mỗi 5 đinh, xoay theo tiếp tuyến; số 1/200 đỏ, 50 và 150 xanh, 100 đỏ (cấu hình được) |
| 5 | **Lớp chỉ tích luỹ** | động (chỉ thêm) | Surface giữ nguyên qua các frame, mỗi frame vẽ thêm các dây mới |
| 6 | Đinh | tĩnh | Đầu đinh đồng/bạc: gradient tròn + điểm sáng + bóng nhỏ; vẽ **trên** lớp chỉ |
| 7 | Dây đang căng | động | Đoạn từ đinh cuối cùng tới đầu ngón tay (+ đoạn mờ ra ngoài khung tới cuộn chỉ) |
| 8 | Tờ hướng dẫn | gần tĩnh | Giấy A4 in bảng số đinh, đặt lệch góc trên trái; ô bước hiện tại được tô/gạch |
| 9 | Bóng tay | động | Alpha của sprite tay chuyển đen, blur 10–14px, offset (8,12), opacity 0.3–0.4 |
| 10 | Tay | động | Tay cầm chỉ + tay dò giấy |
| 11 | Overlay | động | Bộ đếm bước, thanh tiến độ, tiêu đề, watermark (bật/tắt) |
| 12 | Hậu kỳ | toàn frame | Camera transform, vignette, grain, LUT màu ấm nhẹ |

Lớp 1–4 và 6 render **một lần** (cache); lớp 8 render lại chỉ khi đổi hàng.

Cài đặt (task 2.2, `render/scene.py`): lớp 1–4 gộp thành ảnh RGBA đục `below`, lớp 6 thành ảnh RGBA **premultiplied** trong suốt `pins` (lưu ý `skia.Image.toarray` mặc định trả unpremultiplied, phải truyền `alphaType=kPremul`). Cache trong bộ nhớ theo (scene config, số đinh, quy ước đánh số).
- Nền `texture`: dùng `background.file` (co phủ khung hình); thiếu file thì sinh **vân gỗ thủ tục** (ván, vân uốn quanh mắt gỗ, đốm nhỏ; deterministic theo `background.seed`). Kiểu gỗ `background.wood_style`: `light_oak` (giống video mẫu), `whitewash`, `honey_pine` (nhiều mắt gỗ), `teak`, `walnut`, `rustic_barn` (gỗ cũ, ván rõ); hướng vân `background.grain`: `vertical` | `horizontal`; `fallback_color` (tuỳ chọn) ghi đè màu gỗ. Có thể đặt ảnh thật ở `assets/textures/` và trỏ `file` tới.
- Mặt khung: noise nhẹ `board.face_noise` (mặc định 0,008 ≈ ±2/255), đủ nhỏ để không ảnh hưởng test khớp preview.

## 3. Vẽ sợi chỉ

### 3.1 Độ mờ khớp với thuật toán
Thuật toán dùng opacity `α` ở độ phân giải `R_alg`. Khung trong video có đường kính `P` px. Để cùng độ tối trên một đơn vị diện tích:

```
α_render = α · P / R_alg
nếu α_render > 1:  width_px = α_render, alpha = 1     (dây dày hơn 1px)
ngược lại:         width_px = 1.0,      alpha = α_render
```
~~Vẽ bằng skia với antialias, blend `SrcOver`~~ **Cài đặt (task 2.3, `render/canvas.py`): lớp chỉ dùng chính bộ rasterize và mô hình tối màu của Generator** (`geometry.lines.chord` + `darkness.apply_coverage`, numba) thay vì nét vẽ skia. Lý do: skia khử răng cưa khác Xiaolin Wu và blend trong miền sRGB, không thể khớp preview tới MSE < 1e-3; CLAUDE.md cũng yêu cầu một mô hình tối màu duy nhất.
- Vùng chỉ là ô vuông S×S đặt tại toạ độ nguyên; `scene_geometry(..., resolution=R)` đặt đinh **đúng vị trí `render_preview(size=S)`** (vòng đinh bán kính `S/2 − S/R` ≈ `rim_inner − inset`), tâm khung lệch < 0,5 px so với `board.center`. Vì vậy `P = S − 2S/R` và `α_render = α · S / R` (tương đương công thức trên).
- Thêm dây tăng dần (`commit_to(k)`, chỉ thêm, không bớt), cùng thứ tự phép nhân với `render_brightness` nên **trùng bit**. Màu: `lin = face_lin·B + thread_lin·(1 − B)` với `face_lin` là pixel mặt khung của cảnh (có noise), mã hoá sRGB bằng LUT 16-bit (sai ≤ 1 mức); pixel không có chỉ giữ nguyên.
- `α_render > 1` (chỉ dày hơn 1 px) chưa hỗ trợ: cảnh báo và kẹp coverage.
- Các chi tiết §3.2 (điểm tiếp tuyến, biến thiên, dây rung, task 2.6) sẽ làm frame khác preview; test khớp preview chạy với các tuỳ chọn đó tắt.
- Đo được: frame cuối vs preview MSE ≈ 1,9e-5; ghép frame 5–7 ms, cả pipeline ~90–110 fps ở 1080p.
**Test bắt buộc:** frame cuối (bỏ tay và overlay) so với preview cùng kích thước có MSE < 1e-3.

### 3.2 Chi tiết tạo cảm giác thật
- **Điểm tiếp xúc đinh:** đầu dây không nằm ở tâm đinh mà ở **mép tiếp tuyến** (lệch ±bán kính đinh tuỳ chiều quấn), nên các dây quanh đinh tạo "bó" tự nhiên thay vì hội tụ một điểm.
- **Biến thiên nhẹ:** mỗi dây random độ sáng ±3% và opacity ±5% (seed cố định).
- **Hiệu ứng dây mới:** dây vừa móc xong rung tắt dần trong 0,2–0,3 s (lệch ngang theo sin giảm dần biên độ 1–2px tại giữa dây), hơi sáng/đậm hơn rồi "lắng" về giá trị chuẩn. Chỉ áp dụng khi tốc độ < ~10 dây/s. Kỹ thuật: dây "đang rung" vẽ ở lớp động 7; khi ổn định mới commit vào lớp 5.
- **Đoạn chỉ tự do:** từ đầu ngón tay ra mép frame (hướng cuộn chỉ), vẽ đường cong Bezier hơi chùng, opacity thấp hơn. *(Chưa làm: gắn với tay, giai đoạn 3.)*

Cài đặt (task 2.6, `render/canvas.py`, bật/tắt trong `thread:` của scene; tắt hết thì frame cuối vẫn trùng preview):
- `tangent_offset`: với A→B→C, dây đến B lệch `r = pins.radius_px` vuông góc với dây, **ra ngoài lòng chữ V** (đinh nằm trong chỗ uốn, như dây căng quấn mặt ngoài đinh); dây rời B lệch r về phía ngược hướng dây đến. Đầu dây đầu tiên và cuối cùng ở tâm đinh. Dây vẽ thẳng giữa hai điểm tiếp xúc (sai số O(r²/L)).
- `jitter` (±3% độ sáng) và `opacity_jitter` (±5%): mô hình tối màu chỉ có một màu chỉ nên cả hai quy về hệ số độ đậm từng dây `α_k = α(1 ± jitter)(1 ± opacity_jitter)`, seed `thread.seed`.
- `fresh_vibration`: dây kéo ≥ 0,1 s (< 10 dây/s) rung 0,25 s sau khi móc: lệch ngang `1,5 px·(S/800)·sin(πs)·e^{−t/0,07}·cos(2π·14·t)` (đa tuyến 12 đoạn), đậm thêm 30%·e^{−t/0,07}; vẽ ở lớp động, commit vào lớp tích luỹ khi lắng (giữ thứ tự). Dây đang kéo đi từ điểm tiếp xúc ở đinh xuất phát.
- So với preview (Tesla 1080p): MSE từng pixel 1,4e-2 (sợi dịch vị trí, đúng ý đồ) nhưng sau blur σ=3 chỉ 3,3e-4, độ sáng trung bình lệch 0,002.

## 4. Đinh và vành số

- Toạ độ đinh lấy từ `geometry/pins.py` (cùng quy ước với Generator).
- Hình học: `board.diameter_px` là đường kính **ngoài** (gồm vành); vành rộng `rim_width_px`; đinh nằm trên vòng bán kính `rim_inner − pins.inset_px` (mặc định 8 px). Đường kính vòng đinh chính là `P` ở §3.1.
- Số trên vành: chỉ khi `labels_every > 0`; vẽ nhãn chia hết cho `labels_every` và mọi nhãn trong `highlight` (key là số đinh 1-based, nên phụ thuộc N). Chữ nằm theo tiếp tuyến, giữa dải vành; nửa dưới xoay thêm 180° để luôn đọc thuận. Font: `label_font` nếu có, không thì Bahnschrift/Roboto Condensed/Arial (condensed, đậm 600).
- Đầu đinh: bán kính 2,5–3,5 px (ở 1080p), gradient `#c9a45c → #7a5a22`, chấm sáng lệch trên trái, bóng lệch dưới phải 1–2px.
- Số: font sans condensed, cỡ ~14px, xoay theo góc đinh; số đặc biệt tô màu.

## 5. Bàn tay

### 5.1 Asset
| Phương án | Chân thực | Công sức | Ghi chú |
|---|---|---|---|
| A. **Tự chụp tay thật** nhìn từ trên xuống trên phông xanh/trắng, 6–10 tư thế (kẹp chỉ, móc chỉ, duỗi, nghỉ trên giấy, chỉ ngón trỏ), tách nền bằng `rembg` | Cao | Trung bình | **Khuyên dùng cho Level 2.** Chụp cả cẳng tay để tay "đi vào" từ mép frame như video mẫu |
| B. Vẽ vector (Inkscape/Figma), tô gradient | Thấp–vừa | Trung bình | Hợp phong cách hoạt hình/minimal |
| C. **Mô hình 3D tay (Blender, rig sẵn)** render camera orthographic từ trên xuống: sprite sheet nhiều góc xoay × nhiều tư thế, có alpha + pass bóng | Rất cao, đồng nhất | Cao | **Level 3.** Có thể render 36 góc × 6 tư thế |
| D. Ảnh AI tạo | Vừa | Thấp | Chú ý license, sự đồng nhất giữa các tư thế |

Mỗi sprite có file meta JSON:
```json
{ "pose": "pinch", "file": "pinch_01.png", "fingertip": [412, 88], "wrist": [300, 520],
  "arm_direction_deg": 245, "scale_ref_px": 180 }
```
`fingertip` = điểm kẹp chỉ (gắn vào vị trí đinh), `arm_direction` = hướng cẳng tay trong ảnh gốc.

### 5.2 Đặt tay trong frame
- **Neo vai** ngoài khung: trái-dưới và phải-dưới (video mẫu tay vào từ trái và phải). Chọn tay theo vị trí đinh đích (nửa trái thì tay trái, có vùng trễ hysteresis để không đổi tay liên tục), hoặc cố định một tay.
- Xoay sprite quanh `fingertip` sao cho hướng cẳng tay trỏ về neo vai.
- Scale 0,95–1,08 theo khoảng cách tới vai (tay vươn xa trông "duỗi" hơn), tuỳ chọn đổi sang sprite "duỗi" khi xa.

### 5.3 Chuyển động (mỗi dây `p_i → p_{i+1}`)
1. **Kéo chỉ:** đầu ngón tay đi từ đinh `p_i` tới `p_{i+1}` theo Bezier bậc 2, điểm điều khiển lệch vuông góc 4–8% độ dài (quỹ đạo cong tự nhiên), easing `easeInOutCubic`.
2. **Móc đinh:** vòng tròn nhỏ quanh đinh (bán kính ~6px, 0,12–0,2 s), đổi sprite `pinch` sang `hook` rồi về `pinch`.
3. Trong lúc kéo, dây đang căng = đoạn `p_i → fingertip`. Khi móc xong thì commit dây `p_i → p_{i+1}`.
4. **Nhiễu sống động:** Perlin noise 1–2px vị trí, ±1,5° góc; "thở" scale ±0,5%.

### 5.4 Khi Draw Speed cao (nhiều dây/giây)
Mắt người không theo kịp từng đinh, nên:
- Mốc thời gian của các dây vẫn theo timeline (dây vẫn xuất hiện đúng tốc độ).
- Vị trí tay = **lò xo giảm chấn tới hạn** (critically damped spring) đuổi theo đinh đích hiện tại, thời gian đáp ứng τ = 0,08–0,15 s, nên tay "lướt" quanh vành giống tua nhanh.
- **Motion blur:** render tay ở 4–6 vị trí sub-frame rồi trung bình (hoặc directional blur theo vận tốc).
- Dây đang căng nối từ đinh vừa commit tới đầu ngón tay (vẫn hợp lý trong mắt người xem).
- Trên ngưỡng ~60 dây/s: tuỳ chọn ẩn tay dần (fade) hoặc giữ tay quét.

### 5.5 Tay thứ hai (dò tờ giấy)
- Nằm trên tờ hướng dẫn, ngón trỏ chỉ vào hàng hiện tại; khi hết hàng thì trượt xuống hàng sau (0,4 s, easing).
- Thỉnh thoảng (mỗi 15–30 s video) lật trang: đổi trang giấy với hiệu ứng trượt nhẹ.

## 6. Camera

| Pha | Hành vi |
|---|---|
| Intro (1,5–3 s) | Bắt đầu zoom 2,2–2,8× vào một đoạn vành đinh, pan chậm dọc vành, rồi zoom ra toàn cảnh (easeInOut). Tuỳ chọn chèn clip quay thật làm intro (ffmpeg concat) |
| Đan | Toàn cảnh, trôi nhẹ kiểu cầm tay (noise 2–4px, xoay ±0,2°); tuỳ chọn zoom 1,3× bám vùng đang đan ở tốc độ chậm |
| Outro (2–4 s) | Tay rút ra khỏi khung, push-in chậm 1,0 → 1,06; tuỳ chọn: chuyển sang so sánh với ảnh gốc (wipe/crossfade), hoặc "nheo mắt" (blur nhẹ) để thấy rõ chân dung |

Để zoom không vỡ nét: render cảnh ở 1,5× độ phân giải đích rồi crop/scale (hoặc render vector trực tiếp với transform của skia, cách này tốt hơn).

Cài đặt (task 2.7, `render/camera.py`, `render/compositor.py`):
- Mỗi frame có `View(tâm, zoom, xoay)`; frame 1× được biến đổi bằng `cv2.warpAffine` (bilinear, biên reflect).
- **Intro:** trong `intro_hold_portion` (0,5) đầu của intro, zoom `intro_zoom` vào điểm giữa dải vành tại góc `intro_focus_deg` (mặc định 255°, gần đáy) và pan `intro_pan_deg` (30°, ngược chiều kim đồng hồ) nếu `intro_pan`; sau đó zoom ra (zoom giảm theo cấp số nhân, tâm về giữa khung, easeInOut). Trong intro chưa có dây nên dùng **ảnh tĩnh render sẵn ở ×`intro_zoom`** làm nguồn khi zoom ≥ 1,25 → nét (đo: phương sai Laplacian > 1,5× so với phóng frame 1×).
- **Đan + outro:** rung tay = tổng 3 sin chậm (0,13/0,29/0,47 Hz), biên độ tối đa `handheld_noise_px` và `handheld_rot_deg`, tăng dần 0,6 s sau intro; overscan nhẹ (~1%) và kẹp tâm theo khung nhìn đã xoay để **không bao giờ lộ mép**. Outro: zoom 1 → `outro_push_in` hướng về tâm khung tròn, easeInOut. Chưa làm: zoom 1,3× bám vùng đang đan, wipe/crossfade so sánh ảnh gốc, "nheo mắt".
- **Hậu kỳ (lớp 12):** vignette (tối dần từ 35% bán kính, góc còn `1 − vignette`), warmth (gain R/G/B = 1 + w·(0,6; 0,15; −0,6)), grain (6 tile noise blur nhẹ, std ≈ `grain`·0,35·255·1,6, chọn tile + dịch theo chỉ số frame → deterministic). Một kernel numba song song, áp trên sRGB. Thumbnail = frame cuối của video (có camera + hậu kỳ).

## 7. Timeline và Draw Speed (`timeline.py`)

### 7.1 Tham số
```yaml
timing:
  fps: 30
  intro_s: 2.0
  outro_s: 3.0
  mode: target_duration       # target_duration | lines_per_second | realtime
  target_duration_s: 24       # TỔNG thời lượng video = intro + vẽ + holds + outro (mode target_duration)
  lines_per_second: 150       # mode lines_per_second
  speed_profile: ramp         # constant | ramp | custom
  realtime_seconds_per_line: 1.5   # mode realtime
  custom_curve: [[0, 0.2], [0.3, 1.0], [1, 1.0]]   # profile custom: [tiến độ, tốc độ tương đối], nội suy tuyến tính
  ramp:
    slow_lines: 12            # vài dây đầu chiếu chậm cho người xem hiểu cách làm
    slow_seconds_per_line: 0.25   # 12 dây ~ 3 s (video mẫu: ~4 s mới vài chục dây)
    accel_portion: 0.15       # 15% THỜI GIAN vẽ tăng tốc theo hàm mũ (theo thời gian)
    end_slow_lines: 5         # vài dây cuối chậm lại, có "khoảnh khắc hoàn thành"
  holds: [ { at_progress: 0.5, seconds: 1.0 } ]   # tạm dừng ở các mốc (hợp với video kể chuyện)
```

### 7.2 Cách tính
Cài đặt (task 2.4, `render/timeline.py`): lịch tính **theo từng dây** `d[k]` giây (tương đương tích phân `v(t)` nhưng đếm chính xác).
- `ramp`: `slow_lines` dây × `slow_seconds_per_line` → tăng tốc **theo hàm mũ của thời gian** `v(t) = v₀·e^{λt}` trong `accel_portion × T_draw` giây (thời điểm kết thúc dây thứ i: `ln(1 + λ(i+1)/v₀)/λ`) → chạy đều `v_cruise` → `end_slow_lines` dây cuối giảm tốc đối xứng về tốc độ chậm. **Lưu ý:** spec cũ ghi `accel_portion` = 15% *số dây*; với 4000 dây, tăng tốc mũ từ 1 lên ~200 dây/s trên 600 dây tự nó mất ≥ 16 s nên video 24 s không khả thi, vì vậy đổi thành tỉ lệ *thời gian*. Mặc định `slow_seconds_per_line` đổi 1,0 → 0,25 (1,0 làm 12 dây đầu chiếm nửa video 24 s).
- `target_duration`: số frame = `round(target · fps)`; phần vẽ kết thúc tại `(n_frames − 1)/fps − outro` (frame cuối luôn đủ K dây); `v_cruise` giải bằng chia đôi; nếu riêng phần chậm đã dài hơn thời gian vẽ thì co tỉ lệ và cảnh báo. `lines_per_second`: `v_cruise = lines_per_second`, thời lượng suy ra. `realtime`: mỗi dây `realtime_seconds_per_line`, bỏ qua profile.
- `holds`: dừng sau `floor(at_progress · K)` dây (gộp nếu trùng), tính vào tổng thời lượng.
- Frame `f` hiển thị tại `t_f = f/fps`, gồm mọi dây đã kết thúc trước `t_f`; `progress[f]` = phần lẻ của dây đang kéo; `phase[f]` ∈ intro/draw/hold/outro.
- `markers.json`: fps, n_frames, duration, intro_end, draw_end/outro_start, tốc độ chạy đều, mốc 25/50/75/100% (thời gian + frame đầu tiên đạt), holds.

- Định nghĩa vận tốc `v(t)` (dây/giây) theo profile, tích phân thành số dây tích luỹ `L(t)`; scale sao cho `L(T_draw) = K`.
- Frame `f` ở thời điểm `t_f`: commit các dây `⌊L(t_{f−1})⌋ … ⌊L(t_f)⌋−1`; phần lẻ `L(t_f) − ⌊L(t_f)⌋` = tiến độ dây đang kéo (vị trí tay trên quỹ đạo).
- Xuất thêm `markers.json` (thời điểm 25/50/75/100%) để người dựng video kể chuyện căn lời thoại.

### 7.3 Bảng tham khảo
| Số dây | Thời lượng đan | Tốc độ trung bình |
|---|---|---|
| 4000 | 20 s (giống mẫu) | ~200 dây/s |
| 4000 | 60 s | ~67 dây/s |
| 4000 | 5 phút (video nền) | ~13 dây/s, thấy rõ từng dây |
| 4000 | realtime (~1,5 s/dây) | ~1,7 giờ (dùng cho livestream/ASMR) |

## 8. Overlay và âm thanh (tuỳ chọn)
- Overlay: `Bước 1.234 / 4.000 · Đinh 87 → 143`, thanh tiến độ mảnh dưới đáy, tiêu đề đầu video, watermark góc. Tất cả bật/tắt, đổi font/màu.
- Âm thanh: tiếng "tách" nhẹ mỗi lần móc đinh (random pitch ±10%); khi tốc độ cao gộp thành tiếng sột soạt liên tục; nhạc nền từ file người dùng; ghép bằng ffmpeg.

## 9. Pipeline render và hiệu năng

```
init: load JSON → pins → timeline → cache static layers → mở ffmpeg pipe
for f in frames:
    t = f / fps
    commit các dây mới vào thread_surface            (skia, incremental)
    canvas = static_bg.copy()
    draw thread_surface, pins_layer, active_thread, sheet, hand_shadow, hands, overlay
    apply camera transform + post fx
    ffmpeg.stdin.write(canvas.tobytes())             (RGBA → yuv420p bởi ffmpeg)
close pipe → mux audio (nếu có)
```
- ffmpeg: `-f rawvideo -pix_fmt rgba -s 1080x1920 -r 30 -i - -c:v libx264 -preset veryfast -crf 19 -vf <màu> -pix_fmt yuv420p -movflags +faststart`.
  - `<màu>` = `scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv`: chuyển RGB→YUV theo **BT.709** và gắn tag đủ (matrix/primaries/transfer). Mặc định ffmpeg dùng BT.601 không tag, trình phát hiểu là BT.709 nên màu lệch. Sai số khứ hồi đo được ≤ 1/255 mỗi kênh.
  - Tìm ffmpeg: biến môi trường `STRINGART_FFMPEG`, rồi `PATH`, rồi binary của `imageio-ffmpeg`. Cài đặt: `render/encoder.py` (`VideoEncoder`, context manager; lỗi ffmpeg báo `EncoderError` kèm log, lỗi giữa chừng thì xoá file dở).
- **Mục tiêu:** ≥ 15 frame/s render ở 1080×1920 (video 24 s ≤ 1 phút).
- Chế độ `--preview`: 1/2 độ phân giải, 15 fps, không motion blur (`render.preview_scene` scale mọi kích thước px của cảnh).
- Cài đặt Level 1 (task 2.5): `stringart render` → `render.render_video`: lớp tĩnh (cache) + `ThreadCanvas` + `Timeline` + `VideoEncoder`; ghi `<tên>.mp4`, `<tên>.thumb.png` (frame cuối), `<tên>.markers.json`. Tay, tờ giấy, camera, hậu kỳ, overlay chưa render (CLI in ghi chú nếu cảnh bật chúng). `--alpha`, `--frames-only` chưa làm.
- **Lớp 7 khi chưa có tay:** dây đang kéo vẽ từ đinh vừa rời tới điểm `progress` trên dây cung (cùng rasterizer/mô hình tối màu, không commit). Nhờ vậy đoạn chậm đầu video không đứng hình (đo: 0/150 frame đứng so với 122/150 khi chỉ commit dây hoàn chỉnh).
- Đầu ra thêm: `--alpha` xuất ProRes 4444 / PNG sequence trong suốt chỉ gồm khung + chỉ (để chồng vào video khác); `--frames-only` PNG sequence; thumbnail = frame cuối.

## 10. Preset cảnh
| Preset | Mô tả |
|---|---|
| `topdown_wood_vertical` | Giống video mẫu: 9:16 (1080×1920), bàn gỗ sáng, khung trắng vành kem, chỉ xanh đen, tờ giấy, hai tay |
| `topdown_wood_landscape` | Bản ngang 16:9 (1920×1080) của video mẫu: khung giữa, gỗ sồi vân ngang, tờ giấy bên trái, tay từ dưới lên |
| `dark_studio` | Nền đen nhám, khung đen, chỉ trắng, đèn spot vignette mạnh |
| `minimal_bg` | Không tay, không giấy, nền phẳng, chỉ dây hiện dần, cho video nền thuyết trình (16:9) |
| `horizontal_wood` | 16:9 (1920×1080), khung lệch phải, chừa chỗ chữ bên trái (không tờ giấy), gỗ walnut vân ngang, video 30 s |

## 11. Tiêu chí "hấp dẫn" để tự đánh giá
- Trong 3 giây đầu người xem hiểu "đây là tranh làm từ chỉ" (dây đầu chậm + zoom vào đinh).
- Khuôn mặt bắt đầu nhận ra được ở khoảng 30–40% thời lượng (đây là "hook"; có thể chỉnh profile tốc độ để đạt).
- Không có frame nào tay "nhảy cóc" hoặc xoay lật bất thường.
- Khung cuối sắc nét, giữ ≥ 2 s.
