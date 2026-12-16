# 04. Đặc tả mô phỏng và xuất video (Simulator)

## 1. Mục tiêu

- Input: `*.stringart.json` + scene config + Draw Speed. Output: MP4 chân thực, sinh động, đủ hấp dẫn để đăng mạng xã hội hoặc làm video nền.
- **Khung hình cuối phải khớp `preview.png`** của Generator (cùng mô hình tối màu).
- Ba mức thực hiện, làm lần lượt:
  1. **Level 1, chỉ dây:** các dây xuất hiện dần trên khung (không tay). Đủ cho video nền tối giản.
  2. **Level 2, tay 2D sprite:** tay người thợ đi chỉ qua từng đinh (kéo căng, vòng đinh, giật căng), chỉ tự do ra cuộn, bóng đổ, camera. Không có tờ hướng dẫn hay tay dò hàng (§5).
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
| 7 | Dây đang căng | động | Đoạn từ điểm tiếp xúc đinh vừa móc tới đầu ngón tay (§5.6) |
| 8 | *(bỏ)* | | Trước đây là tờ hướng dẫn; đã bỏ (§5). Giữ số thứ tự để không đổi số các lớp sau |
| 9 | Bóng tay | động | Alpha của sprite tay chuyển đen, blur 10–14px (tăng theo độ cao tay), offset theo hướng sáng, opacity 0.3–0.4; vẽ sau camera (§5.7) |
| 10 | Tay người thợ | động | Đoạn chỉ tự do ra cuộn (dưới) + tay đi chỉ (+ tay giữ chỉ, tuỳ chọn) |
| 11 | Overlay | động | Bộ đếm bước, thanh tiến độ, tiêu đề, watermark (bật/tắt); vẽ **sau** hậu kỳ, trong toạ độ màn hình (§8) |
| 12 | Hậu kỳ | toàn frame | Camera transform, vignette, grain, LUT màu ấm nhẹ |

Lớp 1–4 và 6 render **một lần** (cache). Khi bật tay, các thành phần sau được vẽ **sau camera warp**, trong không gian output (§5.7): vòng nút ở đinh đầu/cuối, chỉ tự do, dây căng (lớp 7), tay thứ hai cùng bóng của nó, bóng tay (lớp 9), tay (lớp 10).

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
- **Đoạn chỉ tự do:** từ tay ra mép frame (hướng cuộn chỉ), vẽ đường cong Bezier hơi chùng, opacity thấp hơn. *(Giai đoạn 3, xem §5.6.)*

Cài đặt (task 2.6, `render/canvas.py`, bật/tắt trong `thread:` của scene; tắt hết thì frame cuối vẫn trùng preview):
- `tangent_offset`: với A→B→C, dây đến B lệch `r = pins.radius_px` vuông góc với dây, **ra ngoài lòng chữ V** (đinh nằm trong chỗ uốn, như dây căng quấn mặt ngoài đinh); dây rời B lệch r về phía ngược hướng dây đến. Đầu dây đầu tiên và cuối cùng ở tâm đinh. Dây vẽ thẳng giữa hai điểm tiếp xúc (sai số O(r²/L)). Quy tắc là hàm dùng chung `geometry.lines.tangent_endpoints` / `raster_ends` (generator dùng cùng hàm với r = bán kính thân đinh thật, docs/03 §3.1); video dùng r = bán kính đầu đinh vẽ trong cảnh, nên frame cuối vẫn hơi khác preview.
- `jitter` (±3% độ sáng) và `opacity_jitter` (±5%): mô hình tối màu chỉ có một màu chỉ nên cả hai quy về hệ số độ đậm từng dây `α_k = α(1 ± jitter)(1 ± opacity_jitter)`, seed `thread.seed`.
- `fresh_vibration`: dây kéo ≥ 0,1 s (< 10 dây/s) rung 0,25 s sau khi móc: lệch ngang `1,5 px·(S/800)·sin(πs)·e^{−t/0,07}·cos(2π·14·t)` (đa tuyến 12 đoạn), đậm thêm 30%·e^{−t/0,07}; vẽ ở lớp động, commit vào lớp tích luỹ khi lắng (giữ thứ tự). Dây đang kéo đi từ điểm tiếp xúc ở đinh xuất phát.
- So với preview (Tesla 1080p): MSE từng pixel 1,4e-2 (sợi dịch vị trí, đúng ý đồ) nhưng sau blur σ=3 chỉ 3,3e-4, độ sáng trung bình lệch 0,002.

### 3.3 Nhiều màu chỉ (task 5.16, file schema v2)
- **Canvas** `ColorThreadCanvas` (`render/canvas.py`): cùng mô hình lọc màu với generator (03 §3.2). Lớp tích luỹ là độ truyền sáng 3 kênh `T_ch = Π(1 − min(α·c, 1)·s_ch)`, `s = 1 − màu chỉ linear`; màu nhìn thấy là `face_lin · T` (mặt khung của cảnh làm nền). Dây toàn cục g theo thứ tự đan (`order` của schema v2, 02 §4.1); đầu dây tiếp tuyến tính trên **cả đường đi của từng chỉ**, nên frame cuối trùng `compose_filter_rgb(render_transmission(...))` của preview (khác nhau chỉ ở thứ tự nhân từng pixel và LUT sRGB; test MSE < 1e-5, video H.264 < 1e-3). Một chỉ đen một phần cho frame trùng từng bit với canvas đơn sắc. Rung dây mới, jitter, tiếp tuyến dùng như đơn sắc. `scene.thread.color` không áp dụng (màu lấy từ file).
- **Đổi chỉ:** giữa hai phần màu, timeline chèn một quãng `timing.color_change_s` (mặc định 3,5 s, là `Hold` loại `change`, ghi vào `markers.json` mục `color_changes`). Ở mode `target_duration`, tổng các quãng đổi chỉ tối đa 40% thời gian còn lại sau intro / outro / holds; dài hơn thì mỗi quãng co lại (có cảnh báo: tăng `target_duration_s` hoặc sinh với ít `multicolor.parts` hơn).
- **Tay** (`PartHands`, `render/__init__.py`): mỗi phần một `HandAnimator` với đường đi liên tục của phần đó, dùng lại vũ đạo intro / outro (§5.1). 45% đầu quãng đổi chỉ là outro của phần cũ (buộc chốt ở đinh cuối, cắt chỉ, rút tay ra khỏi khung, giữ khung trống `CHANGE_CLEAN_S` = 0,3 s); phần còn lại là intro của phần mới (tay vào, thắt nút chỉ mới ở đinh đầu). Phần cuối giữ outro thường (khung trống 2 s). Các cửa sổ thời gian nối nhau nên luôn đúng một tay hoạt động; sprite nạp một lần, dùng chung. Nút chỉ của mọi phần đã xong vẫn hiện trên đinh, theo màu từng phần.
- **Chỉ tự do và chỉ căng:** vẽ bằng màu của phần đang đan (`PartView.draw_strand`, mô hình lọc màu trên frame). Cuộn chỉ chưa có sprite riêng; chỉ tự do tới `spool_anchor` mang màu chỉ hiện tại.
- **Overlay:** bộ đếm dùng cặp đinh (từ, tới) của từng dây theo thứ tự đan (đường đi không liên tục qua các phần) và có chấm màu của chỉ đang đan cạnh bộ đếm.
- Chưa hỗ trợ: chế độ cinematic (`--hand-frames`, `cinematic-track`) với file v2 (báo lỗi rõ).

## 4. Đinh và vành số

- Toạ độ đinh lấy từ `geometry/pins.py` (cùng quy ước với Generator).
- Hình học: `board.diameter_px` là đường kính **ngoài** (gồm vành); vành rộng `rim_width_px`; đinh nằm trên vòng bán kính `rim_inner − pins.inset_px` (mặc định 8 px). Đường kính vòng đinh chính là `P` ở §3.1.
- Số trên vành: chỉ khi `labels_every > 0`; vẽ nhãn chia hết cho `labels_every` và mọi nhãn trong `highlight` (key là số đinh 1-based, nên phụ thuộc N). Chữ nằm theo tiếp tuyến, giữa dải vành; nửa dưới xoay thêm 180° để luôn đọc thuận. Font: `label_font` nếu có, không thì Bahnschrift/Roboto Condensed/Arial (condensed, đậm 600).
- Đầu đinh: bán kính 2,5–3,5 px (ở 1080p), gradient `#c9a45c → #7a5a22`, chấm sáng lệch trên trái, bóng lệch dưới phải 1–2px.
- Số: font sans condensed, cỡ ~14px, xoay theo góc đinh; số đặc biệt tô màu.
- **Khung dày đinh (tới 600 đinh, giới hạn `MAX_PINS`):** bán kính đầu đinh vẽ = min(`pins.radius_px`, 0,38 × khoảng cách hai đinh), để các đầu đinh không dính thành dải (khung 900 px, 600 đinh: khoảng cách 4,3 px → đầu đinh ~1,6 px). Bước nhãn tăng lên mức tròn kế tiếp (10, 20, 25, 50, 100, …) sao cho hai nhãn cách nhau ≥ 2,2 × `label_size_px` dọc vòng đinh (600 đinh: mỗi 10 đinh một nhãn); `highlight` vẫn luôn vẽ. Bán kính này cũng dùng cho tiếp tuyến dây (`tangent_offset`) và vòng nút (`render/scene.py`: `pin_radius`, `label_every`). Với 200–400 đinh của các preset, không đổi gì.

## 5. Bàn tay người thợ

**Quyết định (2026-12-10):** video mẫu chỉ để tham khảo bố cục và nhịp. Simulator **không** tái hiện tờ hướng dẫn và tay dò hàng. Thay vào đó, nó mô phỏng **tay của một người thợ thủ công đang đi chỉ qua từng đinh**: kẹp sợi chỉ, kéo căng băng qua mặt khung, vòng chỉ qua mặt ngoài đinh đích, giật nhẹ cho chỉ ôm đinh rồi đi tiếp. Người xem phải thấy rõ **mỗi dây hình thành vì tay kéo nó**.

### 5.1 Động tác thật của người thợ (mẫu chuyển động)
Mỗi dây `p_i → p_{i+1}` (thời lượng `d` lấy từ timeline) gồm ba pha nối liền:

| Pha | Tỉ lệ `d` (mặc định) | Động tác | Sprite |
|---|---|---|---|
| 1. Giật căng | 0–15% | Từ đinh `p_i` vừa vòng xong, giật ngắn theo hướng dây mới để chỉ ôm sát đinh; tay vẫn thấp | `tug` → `pinch` |
| 2. Kéo | 15–75% | Ngón cái + trỏ kẹp chỉ, tay **nhấc lên** khỏi mặt khung, kéo sợi chỉ căng băng qua mặt tranh tới **điểm tiếp cận** ngoài vành, cạnh `p_{i+1}` | `pinch` / `pinch_reach` |
| 3. Vòng đinh | 75–100% | Tay **hạ thấp**, đi một cung 180–270° bên ngoài vòng đinh quanh `p_{i+1}`, vòng chỉ qua mặt ngoài đinh; hết pha này thì dây `p_i → p_{i+1}` được commit (đúng `line_end` của timeline) và bắt đầu rung (§3.2) | `wrap_a` → `wrap_b` (bộ v3: chuỗi `wrap_a`, `wrap_1`…`wrap_4`, `wrap_b`) |

- Chiều vòng quanh đinh **cùng phía với `tangent_offset`** (§3.2): chỉ quấn mặt ngoài đinh, phía ngoài lòng chữ V, nên hình học dây và cử chỉ tay khớp nhau.
- **Biến thiên kiểu người:** mỗi dây lệch tỉ lệ các pha ±10%, độ cong đường kéo random, nhiễu vị trí 1–2 px, xoay ±1,5°, "thở" scale ±0,5%; thỉnh thoảng (tuỳ chọn) dừng rất ngắn trước khi kéo. Tất cả seed theo `hands.seed`. Mốc commit vẫn do timeline quyết định.
- **Rút thêm chỉ (tuỳ chọn, chỉ ở tốc độ chậm):** cứ `feed_every_lines` dây (15–25), trong pha kéo tay lùi một đoạn về phía cuộn chỉ rồi quay lại, như người thợ kéo thêm chỉ từ cuộn.
- **Mở đầu** (trong intro): tay đưa chỉ vào, quấn nhanh 2–3 vòng quanh đinh đầu tiên (thắt nút) rồi bắt đầu dây 1. Khi bật tay (và `camera.intro_focus_first_pin`, mặc định bật), intro camera tự nhắm vào góc của đinh đầu tiên thay cho `intro_focus_deg`, để cận cảnh thấy tay buộc chỉ.
- **Kết thúc:** sau dây cuối, quấn 2 vòng chốt ở đinh cuối, "cắt" chỉ (đoạn chỉ tự do biến mất), tay rút ra khỏi khung hình theo hướng vai (0,3–0,7 s). Frame cuối **sạch tay** và giữ ≥ 2 s (cần `outro_s` ≥ 2,3 s; ngắn hơn thì có cảnh báo).
- **Tay thứ hai (tuỳ chọn, `support_hand`, mặc định tắt):** tay không thuận đặt hờ trên vành phía đối diện để giữ khung, hoặc giữ đoạn chỉ tự do cho căng. Nó hiếm khi di chuyển: chỉ dời chỗ (0,5 s, easing) khi tay đi chỉ tiến lại gần hơn `support_min_dist_px`. Không theo từng đinh, không dò tờ giấy.

Cài đặt mở đầu, kết thúc và tay thứ hai (task 3.7, `render/hand.py`; `render_video` truyền `intro_start = 0`, `outro_end` = độ dài video):
- **Điểm ngoài khung:** `offstage_point(vai)` = neo vai + 0,15 × đường kính khung, ra xa tâm khung. Tay đi vào từ đó và rút về đó.
- **Mở đầu** (`intro_s ≥ 0,4 s`; ngắn hơn thì tay chỉ đặt sẵn cạnh đinh đầu):
  - **25% đầu (`enter`):** đầu ngón tay từ ngoài khung tới `rest_xy` cạnh đinh đầu (easeInOut), tư thế `pinch`, tay hạ từ độ cao 0,7.
  - **75% còn lại (`knot`):** 3 vòng quanh đinh đầu ở bán kính `wrap_radius_px` (`wrap_a`, crossfade từ `pinch`), kết thúc đúng điểm xuất phát của dây 1. Trong lúc thắt nút có dây căng từ đinh đầu.
  - Khi có tay, camera intro tự đặt `focus_deg` = góc đinh đầu − `intro_pan_deg`/2 (`CameraRig(focus_deg=…)`), nên đinh nằm trong khung suốt lúc pan.
- **Kết thúc:**
  - Thời gian dành cho động tác = `outro_s − 2 s` (khung sạch `CLEAN_HOLD_S`).
  - **Quấn chốt (`tie`):** 2 vòng quanh đinh cuối, dài `min(0,5 s, 0,4 × thời gian dành cho động tác)`; bỏ qua nếu thời gian đó < 0,5 s.
  - **Cắt chỉ:** dây căng và chỉ tự do biến mất.
  - **Rút tay (`withdraw`):** 0,3–0,7 s về điểm ngoài khung, tay nhấc lên 0,8.
  - **`gone`:** `HandState.visible = False`, không vẽ tay, bóng hay dây.
  - Đinh đầu (sau khi thắt nút) và đinh cuối (sau khi quấn chốt) giữ một vòng chỉ nhỏ (`knot_ring`: bán kính đinh + 0,8 px, độ đậm 3α).
- **Rung tay:** intro và outro có cùng rung tay như các dây. Hệ số rung chuyển dần giữa các pha, không đổi đột ngột: giật căng 0,4 → 1; 30% đầu pha vòng hoặc thắt nút 1 → 0,4; rút tay 0,4 → 1. Test kiểm tra mọi ranh giới pha (kể cả intro/outro) lệch < 0,3 px.
- **Bổ sung khi rà soát 3.4–3.7:**
  - Lò xo của chế độ lướt luôn khởi tạo từ vị trí cử chỉ ở frame đầu, nên tay không bao giờ xuất hiện ở tâm khung.
  - Chế độ lướt chỉ áp trong các pha của dây; trong intro/outro trọng số lò xo về 0. Khi outro còn cách < 0,6 s, trọng số giảm nhanh (τ 0,15 s) để kịp quấn chốt đúng chỗ.
  - Điểm ngoài khung lấy theo vai của tay đang dùng, nên khi `switch_hands` thì tay rút về đúng phía.
  - Outro < 2,3 s: có cảnh báo, và tay vẫn biến mất trước frame cuối.
  - Chuỗi 0 dây: không vẽ tay.
  - Các hằng số px (bước motion blur, khe vòng nút, tốc độ tay thứ hai) quy theo khung 900 px, nên đúng khi chạy `--preview`.
  - `draw_strand` cộng phần phủ của các đoạn tại điểm nối (kẹp ở √2), áp một lần, nên điểm nối giống hệt một đoạn liền.
- **`SupportHand`** (`support_hand: true`):
  - Tay phía còn lại, cần `shoulder_anchors` của phía đó (thiếu thì báo lỗi). Dùng sprite `rest` lật gương (chưa có sprite `support` riêng).
  - Đặt trên vành ở một trong 7 điểm trong dải ±60° quanh hướng vai của nó.
  - Khi tay đi chỉ tới gần hơn `support_min_dist_px`: trượt dọc cung vành (easeInOut, nhấc nhẹ, ≥ 0,5 s, ~600 px/s) tới điểm **gần nhất** đã cách tay đi chỉ ≥ 1,2 × khoảng cách đó.
  - Rút ra cùng lúc với tay đi chỉ. Vẽ (kèm bóng) dưới tay đi chỉ, trên dây.

### 5.2 Asset
| Phương án | Chân thực | Công sức | Ghi chú |
|---|---|---|---|
| A. Tự chụp tay thật nhìn từ trên xuống trên phông xanh/trắng, kẹp một sợi chỉ thật, tách nền bằng `rembg` | Cao | Trung bình | Khó giữ tư thế đồng nhất; không đổi được nail, vòng |
| B. Vẽ vector (Inkscape/Figma), tô gradient | Thấp–vừa | Trung bình | Hợp phong cách hoạt hình/minimal |
| C. **Mô hình 3D (Blender + MPFB2/MakeHuman, CC0)** render orthographic từ trên xuống | Cao, đồng nhất | Trung bình (đã script hoá) | **Đang dùng (task 3.1).** Tạo người, uốn tư thế và render đều chạy bằng script. Đổi nail, vòng, nhẫn không cần render lại |
| D. Ảnh AI tạo | Vừa | Thấp | Chú ý license, sự đồng nhất giữa các tư thế |

**Bộ tay hiện có: `assets/hands/young_female/`**, bàn tay phải của một cô gái trẻ (~22 tuổi, tay thon, da sáng).
- **Nguồn:** MakeHuman/MPFB2, license CC0, dùng thương mại được. Không dùng MANO vì license cấm dùng thương mại.
- **Cách sinh ra** (hướng dẫn cài ở docs/06 §9):
  1. `scripts/hands/blender_hand.py` chạy trong Blender: tạo người, chỉ giữ cánh tay phải, gắn rig `default` (có xương từng đốt ngón), úp bàn tay và uốn ngón theo từng tư thế. **Mọi tư thế dùng chung một cẳng tay** (`FOREARM_DIR`), chỉ cổ tay và ngón thay đổi, để renderer neo sprite theo cánh tay (§5.3). Ngón cái dùng IK để chạm đầu ngón trỏ. Render nhìn từ trên xuống, ánh sáng từ trên-trái, nền trong suốt.
  2. `scripts/hands/pack_hand_sprites.py` chạy trong venv: cắt ngang bắp tay ở mép dưới, cắt gọn ảnh và ghi `hands.json`.
  3. (Task 5.9, bộ v3) Blender render thêm 5 **mức với tới** `arm_0`…`arm_4`: cả cánh tay tới vai, khuỷu gập 105° → 14° so với tay thẳng (IK; cẳng tay vẫn là `FOREARM_DIR`, roll cẳng tay khoá theo tư thế tham chiếu). Camera xoay để bắp tay đi ra ở mép dưới; nửa độ phân giải. Thêm các khung nội suy `wrap_1`…`wrap_4` (wrap_a → wrap_b, ngón trỏ móc thêm) và `tug_1`, `tug_2` (pinch → tug). Packer cắt lớp bàn tay ở giữa cẳng tay: alpha mờ dần từ 0,35 tới 0,5 của đoạn cổ tay → khuỷu (`FOREARM_FADE`); lớp cánh tay bắt đầu từ 0,30 (`ARM_FROM`), nằm dưới phần đục của lớp bàn tay.

Tư thế (6 sprite chính, cùng một bàn tay, cùng ánh sáng; bộ v3 thêm 6 khung nội suy cho pha vòng và pha giật):

| `pose` | Dùng khi |
|---|---|
| `pinch` | Kéo chỉ: cái + trỏ kẹp chỉ, các ngón khác thả lỏng |
| `pinch_reach` | Kéo tới đinh xa vai, cánh tay duỗi |
| `wrap_a`, `wrap_b` | Hai khung của động tác vòng chỉ quanh đinh (`wrap_a` ngón trỏ duỗi dẫn chỉ, cổ tay lệch về phía ngón cái; `wrap_b` ngón trỏ móc, cổ tay lệch về phía ngón út) |
| `tug` | Giật căng, cổ tay ngả về phía sau |
| `rest` | Đặt hờ trên vành (intro, outro, lúc dừng) |
| `support` *(chưa có)* | Tay không thuận giữ khung hoặc giữ chỉ |

Mỗi tư thế gồm các file:

| File | Nội dung |
|---|---|
| `<pose>.png` | Tay + cẳng tay + một phần bắp tay; RGBA straight alpha, sRGB. Bắp tay đi ra ở **mép dưới**, hướng thẳng xuống. Khi đặt tay vào khung hình, cánh tay được kéo dài bằng cách lặp hàng pixel cuối (task 3.2) |
| `<pose>.nails.png` | Mask móng: R = bóng sáng của lớp sơn bóng trắng, G = vùng đầu móng (French tip), B = số thứ tự ngón × 51 (ngón cái 51 … ngón út 255), A = độ phủ. Dùng để tô sơn lúc chạy, giữ nguyên bóng sáng 3D |
| `<pose>.<phụ kiện>.png` | `silver_chain`, `gold_bangle`, `pearl_beads`, `red_string`, `ring`. Render với bàn tay che đúng chỗ (holdout), cắt gọn, đặt theo `offset` |
| `<lớp>.albedo.png`, `.normal.png`, `.surface.png` | (bộ v2, task 5.7) map để relight cho tư thế và từng lớp phụ kiện: albedo + độ phủ; normal + độ cao; √spec + AO. Định dạng và mô hình shading ở `render/relight.py`, docs/09 §B.4 |
| `arm_<k>.png` (+ map relight) | (bộ v3, task 5.9) mức với tới k: cánh tay từ giữa cẳng tay tới chỗ cắt gần vai, đi ra ở mép dưới. Ở bộ v3, `<pose>.png` chỉ còn bàn tay và nửa cẳng tay phía cổ tay, mờ dần dọc cẳng tay |

Chỉ có bộ tay phải; tay trái là ảnh lật gương, các điểm neo cũng lật theo (`HandSpriteSet.left()`). `hands.json` mô tả bộ tay (toạ độ pixel của sprite, x sang phải, y xuống dưới):
```json
{ "name": "young_female", "hand": "right", "license": "CC0-1.0", "light_from": "upper-left",
  "accessories": ["gold_bangle", "pearl_beads", "red_string", "ring", "silver_chain"],
  "poses": { "pinch": {
    "file": "pinch.png", "size": [w, h],
    "fingertip": [x, y], "thread_exit": [x, y], "wrist": [x, y],
    "arm_exit": [x, h - 1], "arm_exit_width": 190, "arm_direction_deg": 101.3, "hand_width_px": 240,
    "nails": { "file": "pinch.nails.png", "offset": [x, y] },
    "accessories": { "ring": { "file": "pinch.ring.png", "offset": [x, y] } } } } }
```
Bộ v2 (task 5.7) thêm `"version": 2`, `"relightable": true`, `"shading": {"light_dir", "normal_blur_px", "hand", "accessories"}` (hệ số đã fit), và `"relight": {"albedo", "normal", "surface", "height_scale"}` ở mỗi tư thế và mỗi lớp phụ kiện. Loader vẫn đọc bộ v1.

Bộ v3 (task 5.9) thêm:
- `"version": 3`;
- `"elbow"` ở mỗi tư thế, có thể nằm ngoài ảnh; cùng `wrist` dùng để căn lớp bàn tay lên lớp cánh tay;
- `"arms": {"arm_0": {"file", "size", "bend_deg", "wrist", "elbow", "shoulder", "arm_exit", "arm_exit_width", "light_dir", "height_range_px", "relight"}}`, trong đó `light_dir` là hướng sáng lúc render trong hệ toạ độ của chính sprite cánh tay (camera đã xoay), còn `shoulder` là khớp vai, nằm dưới chỗ cắt;
- `"sequences": {"wrap": [...], "tug": [...]}`.

Bộ v1/v2 không có `sequences`, nên mặc định là `wrap = [wrap_a, wrap_b]`, `tug = [tug]`.
- `fingertip`: điểm kẹp chỉ (trung điểm đầu ngón cái và đầu ngón trỏ), nơi dây căng gắn vào.
- `thread_exit`: kẽ giữa ngón cái và ngón trỏ, nơi đoạn chỉ tự do rời bàn tay về phía cuộn.
- `arm_exit`: tâm mặt cắt bắp tay ở mép dưới.
- `arm_direction_deg`: góc của vector `fingertip → arm_exit`, tính bằng `atan2(dy, dx)` trong toạ độ ảnh. Khi đặt tay, vector này hướng về vai.
- `hand_width_px` ≈ 1,35 × khoảng cách khớp ngón trỏ ↔ khớp ngón út. Lòng bàn tay thật rộng ~8–9 cm, khung 50–60 cm, nên mặc định `hands.scale` = bề ngang tay / đường kính khung ≈ 0,15.

**Trang trí** (`hands.style`, áp lúc nạp bởi `render/hand.py`, kết quả là sprite RGBA premultiplied):
- `nails`: `natural` | `nude_pink` | `classic_red` | `french` | `glitter` | `pastel` | `custom`.
  - `custom` cần thêm `nail_color: "#rrggbb"`.
  - Màu sơn × độ sáng khuếch tán (tính từ mask R, chuẩn hoá theo phân vị 85%) cộng phần bóng sáng, tính trong miền linear.
  - `french`: nền hồng trong suốt 55% + đầu móng trắng theo mask G.
  - `pastel`: mỗi ngón một màu theo mask B.
  - `glitter`: thêm các hạt lấp lánh theo `style.seed`.
- `bracelet`: `none` | `silver_chain` | `gold_bangle` | `pearl_beads` | `red_string`.
- `ring`: `true` | `false`, nhẫn vàng có đá trên ngón áp út.

Bảng xem thử tạo bằng script: `outputs/hands/styles.png` (6 tư thế × 6 kiểu trang trí).

Muốn thêm kiểu tay hoặc phụ kiện thì sửa `MACRO`, `HAND_TARGETS`, `POSES` hay `build_accessories` trong `blender_hand.py`, rồi chạy lại hai script. Bộ mới đặt ở `assets/hands/<model>/` và chọn bằng `hands.model`.

**Bộ sprite nghiêng (task 5.10, cho cảnh 3/4, §6.1):** `assets/hands/<model>/tilt35/`.
- `views.json` (`tilt_deg`, `z0`, danh sách góc) và 12 thư mục `a000` … `a330`, mỗi thư mục là một bộ v3 hai lớp (12 tư thế / khung, 5 mức cánh tay, nails, phụ kiện), `relightable: false`, `view: {tilt_deg, azimuth_deg}`.
- Render bằng camera trực giao nghiêng 35°, ánh sáng quay theo camera: ánh sáng nướng sẵn đã đúng hướng trên màn hình, không relight.
- Mỗi tư thế / cánh tay có thêm `ground` (affine 2×3: pixel sprite top-down cùng tên → pixel sprite nghiêng, trên mặt bàn) và `lift` (độ cao các điểm neo trên mặt bàn, px top-down). Cánh tay được xoay để bắp tay đi ra ở mép dưới (kéo dài được như top-down).
- Cảnh nghiêng `t°` dùng bộ `tilt*` gần nhất trong ±10°; không có thì báo lỗi.
- Sinh lại: `blender_hand.py -- <raw> --tilt 35` rồi `pack_hand_sprites.py --tilt <raw> <out> assets/hands/<model>` (06 §9).

### 5.3 Đặt tay trong khung hình
- **Tay thuận cố định** (`handedness: right | left`) vươn tới mọi đinh, như người thợ thật. Tuỳ chọn `switch_hands: true` thì đổi tay theo nửa khung của đinh đích, có vùng trễ `switch_hysteresis_deg` và chỉ đổi lúc đang ở pha vòng đinh, khi tay thấp.
- **Neo vai** ngoài frame (`shoulder_anchors`). Sprite xoay quanh `fingertip` sao cho hướng cẳng tay trỏ về vai. Góc xoay đi qua bộ lọc và giới hạn tốc độ góc (`max_turn_deg_s`, mặc định 240°/s), nên không bao giờ lật hay nhảy góc.
- **Bộ v3 (task 5.9), cánh tay thật:** lớp cánh tay (mức với tới) vẽ dưới lớp bàn tay.
  - **Chọn mức với tới:** lấy mức ngắn nhất mà khớp vai của nó (tính theo đầu ngón của tư thế `rest`) vẫn tới được điểm vai. Không mức nào đủ dài thì lấy mức dài nhất. Có vùng trễ: chỉ đổi xuống mức ngắn hơn khi mức đó dư ≥ 4% (`ARM_DOWN_MARGIN`). Đổi mức thì crossfade 0,1 s (`ARM_CROSSFADE_S`).
  - **Góc xoay:** đặt sao cho đường đầu ngón → khớp vai của mức đang dùng trỏ đúng về vai. Bộ lọc góc lọc trực tiếp góc sprite, nên khi đổi mức tay vẫn xoay trong giới hạn tốc độ.
  - **Căn hai lớp:** lớp cánh tay khớp lớp bàn tay qua phép đồng dạng hai điểm (cổ tay, khuỷu) và dựng trên tư thế tham chiếu, nên không xê dịch khi đổi tư thế bàn tay.
  - **Kéo dài:** chỉ đầu bắp tay của lớp cánh tay còn kéo dài bằng `BORDER_REPLICATE`; lớp bàn tay dùng biên trong suốt.
  - **Vai lùi:** khi đầu ngón tới gần vai hơn mức với tới ngắn nhất (đo theo hướng tâm khung → vai), vai lùi ra xa đúng phần chênh (`HandRig.shoulder`), như người ngả ra sau. Nhờ vậy lúc rút tay ra khỏi khung, cánh tay không quay ngược vào khung.
  - **Điều kiện với vai:** cánh tay thẳng chỉ dài khoảng 8 lần bề ngang bàn tay. Muốn không thấy phần kéo dài thì điểm vai phải nằm ngoài khung, đồng thời cách đinh xa nhất không quá tầm với đó. Hai preset `topdown_wood_vertical` và `horizontal_wood` đã dời vai cho đạt điều kiện này (task 5.9).
- Xa vai thì dùng `pinch_reach` và scale 1,0–1,05; gần vai dùng `pinch` và scale 0,95–1,0. Đổi sprite qua crossfade 2–3 frame.
- **Độ cao tay `h ∈ [0, 1]`** (0 = sát mặt khung khi vòng đinh, 1 = nhấc cao khi kéo; dạng `sin` theo pha). Độ cao ảnh hưởng tới:
  - scale: thêm `+4%·h`;
  - bóng: offset `(0,5 + h)·shadow.offset`, blur `+50%·h` (§5.7).

  Đây là chi tiết chính làm tay "nổi" thật thay vì dán phẳng.

Cài đặt (task 3.2, `render/hand.py`):
- **`HandRig`** chuẩn bị sprite. Mỗi tư thế được áp kiểu trang trí (`hands.style`) rồi thu nhỏ một lần về cỡ khung hình. Hệ số thu nhỏ chung cho mọi tư thế, lấy theo bề ngang tay của tư thế `rest`: `hands.scale × đường kính khung / hand_width_px`. Tham số `detail` để dành cho việc render nét khi camera zoom (task 3.6). Tay trái là bản lật gương.
- **`place(xy, t, pose, height, side, blend_from, blend)`:**
  - Hướng `xy → vai` đi qua `AngleFilter`: làm mượt bậc 1 (τ = 0,05 s), giới hạn `max_turn_deg_s` và luôn xoay theo đường ngắn nhất. Vì vậy góc không bao giờ lật, kể cả khi đầu ngón nhảy ngang khung.
  - **Neo theo cánh tay** (sửa ở task 3.3): mọi tư thế dùng chung một cẳng tay khi render Blender (`FOREARM_DIR`), nên chung một góc xoay = hướng đã lọc − hướng `cổ tay → arm_exit` của tư thế `rest`. Vị trí `arm_exit` được tính sao cho đầu ngón tay, trộn theo trọng số crossfade giữa hai tư thế, nằm đúng tại `xy`; khi không crossfade, đầu ngón trùng `xy` tới sai số dấu phẩy động. Nhờ vậy đổi tư thế chỉ làm bàn tay thay đổi, cánh tay không xoay và không hiện hai lần.
  - `with_pose(placement, pose)`: cùng neo, cùng góc, vẽ bằng tư thế khác. `render_blend` trộn các sprite đã warp (uint8, `cv2.addWeighted`) rồi ghép một lần.
  - Scale = (0,95 → 1,05 theo mức vươn: 0 ở đinh gần vai nhất, 1 ở đinh xa nhất) × (1 + 0,04·h).
- **`carry_pose`:** trả về `pinch_reach` khi mức vươn > 0,70 và về lại `pinch` khi < 0,60 (có vùng trễ).
- **`HandSelector`:** dùng tay thuận cố định. Khi bật `switch_hands`, tay đổi khi đinh đích qua khỏi trục dọc giữa khung một đoạn `R·sin(switch_hysteresis_deg)`, và chỉ đổi khi được phép (`allow_switch`; task 3.3 cho phép lúc vòng đinh). Nếu `shoulder_anchors` thiếu neo cho tay đang dùng thì báo lỗi.
- **`render(frame, placement, opacity)`:**
  - `cv2.warpAffine` với `BORDER_REPLICATE`. Hàng pixel cuối của bắp tay được lặp lại theo chiều dọc sprite, nên cánh tay luôn kéo tới mép khung mà không cần ảnh dài hơn.
  - Chỉ warp trong vùng bao của tay và phần cánh tay kéo dài, rồi ghép đè (premultiplied) bằng numba.
  - Đo được: 2,1 ms/frame (trung vị) ở 1080×1920.
  - Phần cánh tay kéo dài đi theo hướng bắp tay trong sprite, có thể lệch vài độ so với hướng vai vì khuỷu tay hơi gập.

### 5.4 Quỹ đạo ở tốc độ chậm (`d ≥ 0,3 s`)
- **Điểm tiếp cận** `a_{i+1}`: ngoài vòng đinh, cách đinh `wrap_radius_px` (≈ 3–4 × bán kính đinh trong cảnh), lệch theo tiếp tuyến về phía bắt đầu cung vòng.
- **Kéo:** Bezier bậc 2 từ điểm cuối cung vòng trước tới `a_{i+1}`, điểm điều khiển lệch vuông góc 4–8% độ dài (random), easing `easeInOutCubic`.
- **Vòng:** cung tròn tâm `p_{i+1}`, bán kính `wrap_radius_px`, tốc độ góc easing. Khi đầu ngón tay đi qua đinh, dây căng gấp tại đinh (§5.6).
- **Giật căng:** dịch 6–10 px theo hướng dây kế tiếp rồi trở lại (spring ngắn).
- Ghép các pha bằng vận tốc liên tục (không có góc gãy vận tốc giữa các pha).

Cài đặt (task 3.3, `render/hand.py`):
- **`LineGesture`:** một dây `a → b` (đinh kế tiếp `c`) trong khung `[line_start, line_end]` của timeline, gồm ba pha.
  - **Giật căng:** `start + tug_dir · 8 px · sin²(π·q')` với `q' = 1 − (1 − q)^1,6`. Kéo nhanh (đỉnh ở ~35% pha) rồi nhả chậm; vận tốc bằng 0 ở hai đầu pha. `tug_dir` là hướng đầu đường kéo. Các kích thước px quy theo khung 900 px.
  - **Kéo:** Bezier bậc 3 từ điểm xuất phát tới điểm đầu cung vòng. Tay cầm đầu đường dài 33% dây cung, phình ngang 4–8% (dấu ngẫu nhiên). Tay cầm cuối trùng tiếp tuyến cung, nên hướng không gãy khi vào pha vòng. Quãng đường theo thời gian là Hermite bậc 3: từ vận tốc 0 tới vận tốc vào cung (1,3 × tốc độ trung bình của cung, giới hạn ≤ 2,5 × quãng/thời gian để đường đi không quay lui). Bảng độ dài cung Bezier có 65 mẫu. Độ cao tay `h = sin(πq)^0,7`.
  - **Vòng:** cung tròn bán kính `wrap_radius_px` (±15%) quanh `b`. Cung đi từ hướng `u_in` (đi tiếp qua đinh) tới hướng `u_out` (về phía `c`) theo phía **không** chứa phân giác trong của chữ V, quét > 90°. Góc theo Hermite: vào với vận tốc khớp pha kéo, ra với vận tốc 0. Dây đến chạm một sườn đinh, vòng qua mặt ngoài và rời từ sườn kia, khớp `tangent_endpoints`. Đầu ngón tay dẫn chỉ nên đi về phía sườn rời. Pha vòng kết thúc **đúng `line_end`**, lúc dây commit. Dây cuối vòng về phía tâm khung.
- **`HandMotion.state(t)`:** hàm thuần của thời gian.
  - Trước dây đầu: tư thế `rest`, cạnh đinh đầu tiên.
  - Sau dây cuối: tư thế `rest` tại điểm kết thúc cung vòng cuối (thắt nút và rút tay ở task 3.7).
  - Tư thế theo pha: `tug` → `pinch`/`pinch_reach` (mức vươn của đinh đích > 0,65) → `wrap_a` (nửa đầu cung) → `wrap_b`. Crossfade 0,05 s; dài hơn thì thấy hai bàn tay chồng nhau.
  - Bộ v3 (task 5.9, `HandMotion(sequences=…)`): pha vòng đi lần lượt qua chuỗi `wrap`, mỗi khung chiếm một phần bằng nhau của pha. Pha giật đi theo độ kéo `sin²` của `LineGesture.position`: cổ tay ngả dần tới khung cuối (`tug`) ở đỉnh rồi trả về `pinch`. Mỗi lần đổi khung đều crossfade 0,05 s từ khung trước.
  - Biến thiên (seed `hands.seed`): tỉ lệ pha ±10% (chuẩn hoá lại để tổng bằng 1), phình đường kéo, bán kính vòng. Rung tay là tổng 3 sin 0,7/1,3/2,1 Hz: vị trí ±1,5 px, xoay ±1,5°, scale ±0,5%; còn 40% trong pha vòng.
  - Gesture được cache theo thứ tự dây, giữ tối đa 64 dây trong bộ nhớ.
- **`HandAnimator(cfg, geometry, frame_size, sequence, line_start, line_end)`:** gom `HandMotion` và `HandRig`. `place(t)` trả về trạng thái và vị trí đặt tay; `draw(frame, t)` vẽ, có crossfade. Chỉ cho đổi tay trong pha vòng.
- **Rút thêm chỉ** (`feed_every_lines` = N > 0, bổ sung khi rà soát 3.4–3.7): cứ mỗi dây thứ N có thời lượng ≥ 0,3 s, tay cầm đầu đường kéo hướng về `spool_anchor` (dài 140 px quy theo khung 900 px). Đường kéo vì vậy vòng về phía cuộn rồi mới tới đinh đích, như khi kéo thêm chỉ; nhịp giật căng cũng theo hướng đó.
- **Dừng ngắn:** 12% số dây đủ cử chỉ (seed) đứng yên trong 15% đầu pha kéo rồi mới đi.
- Dây ngắn hơn 0,3 s: xem §5.5 (task 3.5). Gắn vào `stringart render`: task 3.4.

### 5.5 Khi Draw Speed cao

**Quyết định (2026-12-10, sau khi xem video 6500 dây × 0,2 s): mặc định là `fast_mode: timelapse`.** Tay chỉ lướt quanh vành trông không thật. Video đích phải giống **một video quay người thợ thật rồi tua nhanh (timelapse)**: tay đi qua từng đinh thật, nhịp không đều (lúc nhanh, lúc chậm, mỏi tay, nghỉ tay). Vì mỗi frame timelapse chỉ chụp một khoảnh khắc của chuyển động thật, tay có thể ở **bất kỳ đâu** trên quỹ đạo: đang kéo chỉ băng qua mặt khung, đang quấn đinh, đang giật căng, chứ không phải luôn ở vành.

#### 5.5.1 Chế độ timelapse (mặc định)
- **Thời gian thật:** mỗi dây k có thời lượng thật `D[k] = max(hands.real_seconds_per_line · pace[k], d[k])` (mặc định 5 s; `pace` là nhịp mỏi tay của timeline, §7.1). Cử chỉ được lập trong thời gian thật với **đủ ba pha** (§5.4: giật căng → kéo → vòng đinh), đủ 4 tư thế, dừng nhỏ và kéo thêm chỉ như ở tốc độ chậm, dù dây chỉ chiếm vài frame hay một phần frame.
- **Đồng hồ timelapse** (`TimelapseClock`): ánh xạ thời gian video → thời gian thật, tuyến tính trong mỗi dây, khớp đúng mốc commit (`t = line_end[k]` ↔ cuối pha vòng đinh của dây k). Intro (thắt nút), holds và outro (quấn chốt, rút tay) chạy 1:1 như quay thường. Dây nào trong video còn chậm hơn đời thật thì chiếu 1:1 (không slow-motion).
- **Mỗi frame lấy mẫu** trạng thái tay tại thời điểm thật tương ứng. Bộ lọc góc cánh tay (`max_turn_deg_s`), chuyển tư thế (0,05 s), rung tay và tay giữ (support hand) đều chạy theo thời gian thật. Nhờ vậy cánh tay luôn hướng đúng về vai ngay cả khi tay "nhảy" giữa hai frame, đúng như timelapse thật.
- **Không motion blur** (timelapse thật dùng màn trập ngắn so với khoảng chụp), không lò xo quanh vành; `motion_blur_samples`, `spring_tau_s` chỉ dùng cho `sweep`/`fade`.
- **Aliasing:** nếu số frame mỗi dây là số nguyên (ví dụ 0,1 s ở 30 fps = 3 frame), frame luôn rơi vào cùng pha. Nhịp mỏi tay (§7.1) làm thời lượng dây thay đổi nên tự phá hiện tượng này.
- **Nghỉ tay:** dây có `rest` > 0 (§7.1) bắt đầu bằng pha `rest`: tay thả lỏng (sprite `rest`), nhấc nhẹ (độ cao 0,1), đứng yên tại đinh vừa quấn, chỉ còn rung nhẹ; sau đó mới làm cử chỉ của dây.
- **Đo được** (`tests/test_hand_timelapse.py`, 120 dây × 0,11 s, 30 fps): 16% số frame có đầu ngón tay ở trong 0,8 bán kính vòng đinh (chế độ `sweep`: 0%); bước nhảy trung vị giữa hai frame 143 px (`sweep`: 27 px). Trước khi commit mỗi dây, tay ở pha vòng quanh đúng đinh đích.

#### 5.5.2 Chế độ lướt quanh vành (`fast_mode: sweep | fade`, task 3.5)
Mắt người không theo kịp từng đinh, nên cử chỉ rút gọn dần theo thời lượng dây `d`:

| `d` | Cử chỉ |
|---|---|
| ≥ 0,3 s | Đủ ba pha (§5.4) |
| 0,08–0,3 s | Kéo thẳng hơn + vòng ngắn (cung ~90°), giữ sprite `pinch`, không giật |
| < 0,08 s (> ~12 dây/s) | **Lò xo giảm chấn tới hạn** (critically damped) đuổi theo đinh đích hiện tại (`spring_tau_s` 0,08–0,15 s), tay "lướt" quanh vành như tua nhanh; **motion blur** 4–6 sub-frame (`motion_blur_samples`) |
| > ~60 dây/s | `fast_mode: sweep` (giữ tay quét) hoặc `fade` (tay mờ dần, hiện lại khi chậm lại ở cuối) |

- Mốc commit dây vẫn theo timeline (dây xuất hiện đúng tốc độ). Ở tốc độ cao, dây căng nối từ đinh vừa commit tới đầu ngón tay.
- **Chuyển mức mượt:** vị trí = trộn giữa quỹ đạo cử chỉ và quỹ đạo lò xo với trọng số theo `d`, làm mượt trong ~0,3 s. Không có frame nhảy cóc khi timeline tăng tốc.

Cài đặt (task 3.5, `render/hand.py`). Các ngưỡng đã chỉnh so với bảng trên sau khi đo ở 30 fps: một dây 0,1 s chỉ dài 3 frame, cử chỉ băng qua khung nhảy ~300 px mỗi frame.

| `d` | Hành vi |
|---|---|
| ≥ 0,3 s | Đủ ba pha, đủ 4 tư thế |
| 0,15–0,3 s | Cử chỉ rút gọn theo `intensity = (d − 0,15)/0,15`: pha giật căng × intensity (mất dần), cung vòng thu từ quét đầy đủ về 90° (vẫn kết thúc ở hướng `u_out`), độ phình đường kéo × (0,5 + 0,5·intensity). Tư thế: kéo + `wrap_a`, không `tug`/`wrap_b`. Lò xo bắt đầu trộn vào |
| < 0,15 s | Chỉ `pinch`, không đổi tư thế; lò xo chiếm hoàn toàn |

- **Lò xo quanh vành** (`HandAnimator`, toạ độ cực, tâm khung):
  - Góc: lò xo giảm chấn tới hạn (τ = `spring_tau_s`). Đích = góc hiện tại + **độ lệch trung bình đã làm mượt** (τ 0,4 s) tới ảnh gần nhất của đinh đích. Nếu đuổi theo từng đinh, ở 200 dây/s đích nhảy ±180° vài lần mỗi frame và tay giật qua lại.
  - Tốc độ góc ≤ 2,5 rad/s (≈ 35 px/frame ở 1080p).
  - Bán kính: lò xo riêng (τ 0,25 s, cùng giới hạn tốc độ) về `vòng đinh + wrap_radius_px`. Tay bám vành, không che chân dung.
  - Lò xo được khởi tạo từ vị trí của cử chỉ, nên lúc chuyển không nhảy.
- **Trọng số lò xo `w`:**
  - Đích = `clip((0,3 − d_min)/(0,3 − 0,15))`, với `d_min` là dây ngắn nhất trong 0,6 s sắp tới (nhìn trước). Nhờ vậy `w` lên kịp trước khi timeline tăng tốc theo hàm mũ.
  - `w` làm mượt với τ = 0,3 s.
  - Vị trí trộn theo `1 − (1 − w)³`, để phần cử chỉ (đang nhảy rất nhanh) mất hẳn khi đã nhanh. Độ cao trộn về 0,3. Khi `w` > 0,5 thì tư thế là `pinch` và `phase = "fast"`.
- **Motion blur** (`samples(t, dt)`):
  - N mẫu con trải trên màn trập 0,5 frame, kết thúc đúng t. Dây căng gắn vào mẫu cuối.
  - N = ⌈quãng tay đi được của frame trước × 0,5 / 4 px⌉, tối đa `motion_blur_samples`. Tay đứng yên chỉ 1 mẫu.
  - `render_samples` trộn đều các sprite đã warp rồi ghép một lần.
- **`fast_mode: fade`:** độ mờ 1 → 0 khi tốc độ từ 60 lên 100 dây/s, làm mượt cùng τ.
- **Đo được** (`tests/test_hand_fast.py`, 200 đinh, 30 fps; 10 dây chậm → tăng tốc hàm mũ lên 200 dây/s trong 2 s → giữ 3 s → giảm về 2 dây/s):
  - gia tốc lớn nhất 24,6 px/frame², bằng mức của cử chỉ chậm; đoạn chuyển chỉ 15,9 (trước khi sửa: 494);
  - ở 200 dây/s bước mỗi frame ≤ 35 px, bán kính lệch vành < 1 px.

### 5.6 Sợi chỉ gắn với tay
- **Dây căng (lớp 7)** khi bật tay: đi từ điểm tiếp xúc (tiếp tuyến) của đinh vừa móc tới `fingertip`. Nó thay cho hành vi hiện tại "điểm `progress` trên dây cung" (§9). Trong pha vòng, dây vẽ thành hai đoạn: đinh trước → điểm tiếp xúc đinh đích → ngón tay. Pha vòng bắt đầu khi ngón tay đã ở ngay sau đinh theo hướng dây, nên dây gấp từ đầu pha. Dùng cùng rasterizer và mô hình tối màu, độ đậm của một dây, không commit.
- **Đoạn chỉ tự do:** từ `thread_exit` của sprite tới `spool_anchor` ngoài frame (cuộn chỉ). Vẽ Bezier bậc 2 hơi chùng (độ võng tăng khi tay lại gần cuộn), opacity thấp hơn dây căng, nằm **dưới** sprite tay (bị bàn tay che một phần).
- **Bất biến (test):** mọi frame, đầu dây căng trùng `fingertip` (≤ 0,5 px) và gốc dây trùng điểm tiếp xúc của đinh vừa commit.

Cài đặt (task 3.4):
- **`ThreadCanvas.draw_strand(out, pts, alpha)`:** vẽ đường gấp khúc trong toạ độ frame, kể cả ngoài ô chỉ S×S (vành, mặt bàn). Dùng chung rasterizer Wu và `thread_cover` của mô hình tối màu: `lin = lin·B + thread·(1 − B)`, `B = 1 − min(α·c, 1)`. Đầu vào là sRGB uint8, đổi qua bảng tra 256 mục; đầu ra mã hoá bằng LUT 16 bit như lớp chỉ.
- **`ThreadCanvas.taut_path(line, tip, wrapping)`:**
  - Bình thường: `path_ends[line]` điểm rời (cùng điểm lớp tích luỹ dùng, có `tangent_offset`) → đầu ngón tay.
  - Trong pha vòng: gấp thêm tại điểm đến của đinh đích.
  - Trước dây đầu: từ tâm đinh đầu. Sau dây cuối: từ điểm đến của dây cuối.
  - Độ đậm bằng `alphas[line]` (đúng một dây). Dây căng vẽ **trên** lớp đinh (lớp 7).
- **Ranh giới thời gian:** `HandMotion` dùng đúng quy tắc của `timeline.committed` (`searchsorted(line_end, t + 1e-9, "right")`). Tại `line_end` dây đã commit và cử chỉ của dây sau bắt đầu từ cùng điểm, nên dây căng luôn mọc từ đinh vừa commit.
- **Chỉ tự do** (`free_thread_points`, bật khi `thread.free_end_to_spool`): Bezier bậc 2 từ `thread_exit` tới `hands.spool_anchor`, võng sang ngang 3–10% chiều dài. Tay càng gần cuộn (độ vươn thấp) thì càng võng. Độ đậm 0,7·α. Vẽ trước bàn tay nên bị tay che một phần.
- **`render_video`** khi `hands.enabled`:
  - `ThreadCanvas.render_frame` không vẽ dây đang kéo dọc dây cung nữa (vẫn rung dây mới).
  - Thứ tự vẽ mỗi frame (`draw_hand_layers`): chỉ tự do → dây căng → tay. Sau đó mới tới camera và hậu kỳ. Tạm thời tay vẽ trong không gian 1×, trước camera.
  - *(Đến task 3.6)* ảnh tĩnh độ phân giải cao cho intro bị tắt khi có tay. Từ task 3.6, tay vẽ sau camera nên ảnh nét được bật lại.
  - Đo được: Tesla 5500 dây, preset `topdown_wood_vertical`, 720 frame trong 19,6 s (37 fps, gồm camera và hậu kỳ).

### 5.7 Bóng tay và vẽ trong không gian output
- **Bóng (lớp 9):** alpha của sprite chuyển thành màu đen, blur 10–14 px (tăng theo `h`), offset cùng hướng sáng với bóng khung (§2 lớp 2), opacity 0,3–0,4. Bóng đổ lên cả mặt khung lẫn bàn.
- Tay, bóng và chỉ tự do được vẽ **sau camera warp**, trực tiếp trong không gian output, bằng ma trận camera ghép với transform của sprite. Nhờ vậy tay vẫn nét khi intro zoom 2,5× (sprite gốc có độ phân giải cao hơn nhiều so với kích thước hiển thị). Hậu kỳ (lớp 12) áp sau cùng.

Cài đặt (task 3.6):
- **Thứ tự mỗi frame trong `render_video`:**
  1. Lớp tĩnh + lớp chỉ (1×).
  2. `camera.apply`. Ảnh tĩnh độ phân giải cao cho intro được bật lại cả khi có tay.
  3. `draw_hand_layers(shown, …, camera)` trên ảnh output: vòng nút (task 3.7) → chỉ tự do → dây căng → tay thứ hai + bóng của nó → bóng tay → tay. Ở `fast_mode: fade`, chỉ tự do, dây căng và tay thứ hai mờ cùng tay chính.
  4. Hậu kỳ.
- **Dây trong không gian output:** điểm nhân ma trận camera `C = CameraRig.matrix(view(t))`; độ đậm × zoom (tối đa 1), vì sợi chỉ phóng to thì dày hơn một pixel.
- **Sprite hai mức chi tiết:** mức 0 = cỡ khung (1×); mức 1 = `intro_zoom` × khung (`HandAnimator(detail=…)`). Mức 1 dùng khi zoom ≥ 1,25 (`HIRES_MIN_ZOOM`, cùng ngưỡng với ảnh tĩnh). Vị trí đặt tay luôn tính theo pixel mức 0, rồi đổi sang mức 1 bằng phép co giãn quanh tâm pixel.
  - Một bộ sprite lớn duy nhất thì khi thu nhỏ ở zoom 1 sẽ răng cưa, nên cần hai mức.
  - Đo được: phương sai Laplacian của vùng tay khi zoom 2,5× cao hơn > 1,3× so với phóng mức 0.
  - Sprite gốc rộng ~240 px; mức 1 ở 1080p cần ~340 px, nên phóng nhẹ ~1,4×.
- **Bóng (`HandRig.draw(..., shadow=ShadowSpec)`):**
  - Lấy alpha của tay đã warp và trộn (gồm crossfade và các mẫu motion blur), thu ½ (`INTER_AREA`), Gaussian σ/2, rồi phóng lại và dịch trong cùng một warp.
  - Làm tối `RGB × (1 − opacity·mask)` bằng kernel numba, trước khi ghép tay. Vùng xử lý được nới thêm `|offset| + 3σ`.
  - `HandAnimator.shadow_spec(h, C, zoom)`: offset = `shadow.offset × (0,5 + h)` qua phần tuyến tính của `C`; σ = `blur_px × (1 + 0,5h) × zoom / 2`; opacity = `shadow.opacity ×` độ mờ của tay (fade).
- **Hướng sáng:** `board.shadow_offset_px` mặc định đổi từ (0, 8) thành (5, 8), cùng hướng sáng trên-trái với đinh, sprite tay và bóng tay (8, 12). Test kiểm tra bóng tay và bóng khung trong các preset lệch nhau < 10°.
- **Đo được:** Tesla 5500 dây, `topdown_wood_vertical`: 720 frame trong 16,9 s (43 fps, trước khi có bóng là 52 fps).

### 5.8 Cấu hình (`hands:` trong scene)
```yaml
hands:
  enabled: true
  sprites_dir: assets/hands
  model: young_female          # folder in sprites_dir (§5.2)
  style: { nails: nude_pink, nail_color: null, bracelet: silver_chain, ring: true, seed: 0 }
  handedness: right            # right | left
  switch_hands: false          # true: change hand by board half (hysteresis)
  switch_hysteresis_deg: 20
  shoulder_anchors: { left: [-260, 1900], right: [1340, 1900] }  # v3 sprites: keep within arm reach (§5.3)
  scale: 0.15                  # hand width / board diameter
  relight: true                # v2 sprites: relight for the scene light (opposite shadow.offset), task 5.8
  max_turn_deg_s: 240
  phases: { tug: 0.15, carry: 0.60, wrap: 0.25 }
  wrap_radius_px: 11
  feed_every_lines: 0          # 0 = off; N: every N-th slow line first swings towards the spool
  spring_tau_s: 0.1
  motion_blur_samples: 5       # sweep | fade only
  fast_mode: timelapse         # timelapse (default, §5.5.1) | sweep | fade (§5.5.2)
  real_seconds_per_line: 5.0   # timelapse: real time the craftsman takes per line (x fatigue pace)
  spool_anchor: [1180, 2100]   # off-frame, free thread end
  support_hand: false          # not combinable with switch_hands (validated)
  support_min_dist_px: 260     # support hand moves away when the working hand gets closer
  shadow: { offset: [8, 12], blur_px: 12, opacity: 0.35 }
  seed: 0
```
UI (task 4.1, `ui/logic.py`: `HandChoice`, `apply_hand_choice`, `hand_preview`): mục "Bàn tay người thợ" chỉnh `enabled`, `handedness`, `style.nails` (+ `nail_color` khi `custom`), `style.bracelet`, `style.ring`, có ảnh xem trước tư thế `pinch` trên nền gỗ; chọn preset cảnh thì các ô lấy theo preset, lưu preset thì giữ kiểu tay.
- Tay trái trên preset chỉ có neo vai phải: neo vai trái = đối xứng neo phải qua giữa khung hình, cuộn chỉ cũng lật sang trái.
- Bật tay trên preset chưa có tay (ví dụ `minimal_bg`): neo vai = tâm khung + (0,89 D; 0,93 D), cuộn chỉ = tâm + (0,71 D; 1,16 D) (D = đường kính khung, tỉ lệ lấy từ `topdown_wood_vertical`), đều nằm ngoài khung hình.

Camera: `camera.intro_focus_first_pin: true` (mặc định). Khi có tay, intro nhắm vào đinh đầu tiên; đặt `false` để giữ `intro_focus_deg`.

`sheet:` và `hands.second_hand_on_sheet` đã bỏ khỏi config và preset (task 3.1); config cũ có các key này sẽ báo lỗi. Khi chạy `--preview`, `scale_scene` scale cả các kích thước px của tay (neo vai, cuộn chỉ, bán kính vòng, bóng).

### 5.9 Chế độ cinematic (thử nghiệm, task 5.11, `render/cinematic.py`)
Thay sprite tay chính bằng frame render từng cái trong Blender, cho đoạn ngắn cần cận cảnh đẹp (mặc định: intro). Chỉ cảnh nhìn từ trên xuống.
1. `stringart cinematic-track <json> -s <scene> -o <dir> [--start s] [--end s] [--detail k]` phát lại animation tay của lần render và ghi `track.json`. Mỗi frame gồm:
   - đầu ngón (px bố cục), hướng và khoảng cách tới vai;
   - tư thế + tư thế đang tắt + trọng số;
   - px bố cục mỗi đơn vị Blender, zoom camera × `detail`;
   - 4 góc khung nhìn (tương đối đầu ngón, có lề cho bóng), hướng sáng cảnh;
   - tay trái: các giá trị đã soi gương (rig là tay phải).
2. `blender -b --python scripts/hands/blender_cinematic.py -- <dir> [--samples 32] [--force]`, mỗi frame:
   - trộn tư thế ngón 3D;
   - giải độ gập khuỷu sao cho vai đúng khoảng cách (cẳng tay và bàn tay như sprite);
   - camera trực giao xoay theo hướng tay, 1 px render / px output, chỉ phần trong khung nhìn; mặt trời theo ánh sáng cảnh;
   - ghi `f<frame>.beauty/.nails/.nailtip.png` + `frames.json` (pixel đầu ngón, zoom, thời gian).
3. `stringart render ... --hand-frames <dir>`: frame có trong `frames.json` vẽ ảnh Blender:
   - sơn móng như sprite, bóng tay như §5.7, qua ma trận camera;
   - frame tay ngoài khung: không vẽ tay chính;
   - frame khác: sprite.
   - Chỉ, vòng chỉ và tay đỡ không đổi.
   - Kích thước, fps hay phụ kiện của track khác cảnh thì báo lỗi.

Chi phí đo ở `benchmarks.md` §Task 5.11 (khoảng 1,8 s mỗi frame có tay).

## 6. Camera

| Pha | Hành vi |
|---|---|
| Intro (1,5–3 s) | Bắt đầu zoom 2,2–2,8× vào một đoạn vành đinh, pan chậm dọc vành, rồi zoom ra toàn cảnh (easeInOut). Khi bật tay: cận cảnh đinh đầu tiên, nơi tay đang thắt nút (§5.1). Tuỳ chọn chèn clip quay thật làm intro (ffmpeg concat) |
| Đan | Toàn cảnh, trôi nhẹ kiểu cầm tay (noise 2–4px, xoay ±0,2°); tuỳ chọn zoom 1,3× bám vùng đang đan ở tốc độ chậm |
| Outro (2–4 s) | Tay rút ra khỏi khung, push-in chậm 1,0 → 1,06; tuỳ chọn: chuyển sang so sánh với ảnh gốc (wipe/crossfade), hoặc "nheo mắt" (blur nhẹ) để thấy rõ chân dung |

Để zoom không vỡ nét: render cảnh ở 1,5× độ phân giải đích rồi crop/scale (hoặc render vector trực tiếp với transform của skia, cách này tốt hơn).

Cài đặt (task 2.7, `render/camera.py`, `render/compositor.py`):
- Mỗi frame có `View(tâm, zoom, xoay)`; frame 1× được biến đổi bằng `cv2.warpAffine` (bilinear, biên reflect).
- **Intro:** trong `intro_hold_portion` (0,5) đầu của intro, zoom `intro_zoom` vào điểm giữa dải vành tại góc `intro_focus_deg` (mặc định 255°, gần đáy) và pan `intro_pan_deg` (30°, ngược chiều kim đồng hồ) nếu `intro_pan`; sau đó zoom ra (zoom giảm theo cấp số nhân, tâm về giữa khung, easeInOut). Trong intro chưa có dây nên dùng **ảnh tĩnh render sẵn ở ×`intro_zoom`** làm nguồn khi zoom ≥ 1,25 → nét (đo: phương sai Laplacian > 1,5× so với phóng frame 1×).
- **Đan + outro:** rung tay = tổng 3 sin chậm (0,13/0,29/0,47 Hz), biên độ tối đa `handheld_noise_px` và `handheld_rot_deg`, tăng dần 0,6 s sau intro; overscan nhẹ (~1%) và kẹp tâm theo khung nhìn đã xoay để **không bao giờ lộ mép**. Outro: zoom 1 → `outro_push_in` hướng về tâm khung tròn, easeInOut. Chưa làm: zoom 1,3× bám vùng đang đan, wipe/crossfade so sánh ảnh gốc, "nheo mắt".
- **Hậu kỳ (lớp 12):** vignette (tối dần từ 35% bán kính, góc còn `1 − vignette`), warmth (gain R/G/B = 1 + w·(0,6; 0,15; −0,6)), grain (6 tile noise blur nhẹ, std ≈ `grain`·0,35·255·1,6, chọn tile + dịch theo chỉ số frame → deterministic). Một kernel numba song song, áp trên sRGB. Thumbnail = frame cuối của video (có camera + hậu kỳ).

### 6.1 Góc nhìn nghiêng 3/4 (task 5.10, `render/view.py`, `render/hand_tilt.py`)
- Cấu hình: `view: { tilt_deg: 35, fov_deg: 20 }`. `tilt_deg` = 0 (mặc định) là nhìn thẳng từ trên xuống như cũ. Toạ độ trong yaml vẫn là **bố cục top-down** (kích thước khung hình).
- **Camera:** pinhole nghiêng `tilt_deg` so với phương thẳng đứng, nhìn vào tâm khung tròn từ phía đáy khung hình (phía người thợ), `fov_deg` = góc nhìn dọc. Tâm khung giữ nguyên vị trí và cỡ ngang (tỉ lệ 1); dọc co theo cos(tilt); phía gần to ra, phía xa nhỏ lại.
- **Cảnh phẳng:** dựng top-down trên một canvas mặt phẳng (phủ hết phần bàn camera thấy, rộng hơn khung hình; px mặt phẳng = px bố cục + `offset`) rồi nắn bằng homography H mặt bàn → màn hình. Camera ảo (intro zoom, rung, push-in) là phép 2D sau H: một `warpPerspective` mỗi frame; ảnh tĩnh nét cho intro được nắn sẵn ở ×`intro_zoom`. Điểm lấy nét của intro và tâm push-in được chiếu qua H.
- **Dây, nút, chỉ tự do:** tính trên mặt phẳng, chiếu qua H (dây nằm trên mặt bàn).
- **Tay:** đặt như top-down trên mặt phẳng (§5.3), rồi vẽ bằng bộ sprite nghiêng (§5.2):
  - góc phương vị gần nhất với hướng camera nhìn tay (trễ 2°, đổi góc thì chuyển mờ 0,15 s);
  - ma trận camera ∘ đặt tay ∘ `ground`⁻¹: đúng trên mặt bàn (đầu ngón trên đinh);
  - thêm một affine hiệu chỉnh chung cho lớp bàn tay và lớp cánh tay, đưa các điểm neo nhô cao (khe ngón, cổ tay, khuỷu, vai) về hình chiếu phối cảnh thật theo `lift`;
  - cánh tay kéo dài qua mép dưới sprite (`BORDER_REPLICATE`) ra tới mép khung; không relight; bóng tay offset qua affine cục bộ của H.
- **Bố cục:** vai neo phải nằm ngoài đáy khung **kể cả khi nâng lên độ cao vai** (~15 cm), và trong tầm với như §5.3. Preset `tilted_wood_34` (§10) thoả cả hai.
- Chi phí: vẽ tay 2,7 ms/frame (top-down 2,1 ms), cả video chậm hơn ~10% (canvas mặt phẳng lớn hơn khung ~1,5×).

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
  speed_profile: ramp         # constant | ramp | custom | segments
  realtime_seconds_per_line: 1.5   # mode realtime
  segments:                   # profile segments: các đoạn liên tiếp theo % số dây, mỗi đoạn một tốc độ
    - { portion: 0.25, seconds_per_line: 0.1 }    # 25% số dây đầu: 0,1 s mỗi dây
    - { portion: 0.25, seconds_per_line: 0.05 }   # 25% tiếp theo
    - { portion: 0.02, seconds_per_line: 1.0 }    # 2% tiếp theo: chậm hẳn
    - { seconds_per_line: 0.01 }                  # không có portion = phần còn lại
  custom_curve: [[0, 0.2], [0.3, 1.0], [1, 1.0]]   # profile custom: [tiến độ, tốc độ tương đối], nội suy tuyến tính
  ramp:
    slow_lines: 12            # vài dây đầu chiếu chậm cho người xem hiểu cách làm
    slow_seconds_per_line: 0.25   # 12 dây ~ 3 s (video mẫu: ~4 s mới vài chục dây)
    accel_portion: 0.15       # 15% THỜI GIAN vẽ tăng tốc theo hàm mũ (theo thời gian)
    end_slow_lines: 5         # vài dây cuối chậm lại, có "khoảnh khắc hoàn thành"
    cruise_slowdown: 1.0      # < 1: tốc độ cruise giảm dần tới tỉ lệ này (dồn dây lên sớm, "hook" sớm hơn)
  holds: [ { at_progress: 0.5, seconds: 1.0 } ]   # tạm dừng ở các mốc (hợp với video kể chuyện)
  color_change_s: 3.5         # file nhiều màu: quãng đổi chỉ giữa các phần màu (§3.3), tính vào target_duration_s
  fatigue:                    # nhịp người thật (mỏi tay); mặc định tắt
    amount: 0.2               # độ trôi chậm của tốc độ (độ lệch chuẩn log)
    period_lines: 60          # độ dài tương quan của độ trôi, tính bằng số dây
    jitter: 0.12              # dao động riêng từng dây (độ lệch chuẩn log)
    tiring: 0.1               # dây cuối chậm hơn dây đầu 10% (mỏi dần)
    rest_every_lines: 400     # trung bình mỗi 400 dây nghỉ tay một lần (0 = không nghỉ)
    rest_lines: 4             # một lần nghỉ dài bằng 4 dây trung bình
    seed: 0
```

Profile `segments` (task 4.1, `timeline.segment_durations`):
- Danh sách đoạn theo thứ tự; `portion` là tỉ lệ trên tổng số dây (0..1), ranh giới làm tròn tới dây nguyên. Chỉ đoạn cuối được bỏ `portion` (= phần còn lại); tổng các `portion` ≤ 1, nếu nhỏ hơn 1 thì đoạn cuối kéo dài tới dây cuối.
- Ở mode `lines_per_second` / `realtime`: tốc độ tuyệt đối, độ dài video suy ra (ví dụ 4000 dây với 4 đoạn ở trên: 1000×0,1 + 1000×0,05 + 80×1 + 1920×0,01 + intro/outro = 254,2 s). Ở mode `target_duration`: giữ tỉ lệ tốc độ giữa các đoạn và co giãn cho vừa thời lượng.
- Chuyển đoạn đổi tốc độ ngay (đúng con số người dùng đặt); nhịp mỏi tay (`fatigue`) vẫn áp lên trên nếu bật.
- UI: chọn "Theo từng đoạn (% số dây)", sửa bảng [% số dây, giây mỗi dây] (để trống % ở dòng cuối = phần còn lại), có thể lưu thành preset cảnh mới trong `configs/scene/` (không ghi đè 5 preset có sẵn).

Nhịp mỏi tay (`timing.fatigue`, `timeline.fatigue_factors`):
- Hệ số mỗi dây `pace[k] = exp(amount·x[k] + jitter·ε[k] + ln(1 + tiring)·k/(K−1))`, chuẩn hoá về trung bình 1. `x` là quá trình AR(1) phương sai 1, hệ số `e^{−1/period_lines}`; `ε` nhiễu chuẩn độc lập. Mọi random qua `default_rng(seed)`.
- Nghỉ tay: mỗi dây (trừ dây đầu) có xác suất `1/rest_every_lines` là dây nghỉ; thời lượng của nó cộng thêm `rest_lines` dây trung bình, phần nghỉ `rest[k]` (tỉ lệ của dây) do tay thể hiện (§5.5.1).
- Thời lượng dây trong video nhân với `pace` rồi **chuẩn hoá để tổng không đổi**: `target_duration` vẫn đúng thời lượng, `realtime` 0,2 s/dây vẫn là 0,2 s trung bình. Ví dụ 6500 dây × 0,2 s với `amount 0.25, jitter 0.15, tiring 0.15`: 90% số dây trong 0,11–0,31 s; 200 dây cuối chậm hơn 200 dây đầu ~19%.
- `Timeline.line_pace` (gồm cả phần nghỉ) đặt thời lượng thật của dây ở chế độ timelapse; `Timeline.line_rest` là phần nghỉ.
- Ba preset có tay dùng `amount 0.2, jitter 0.12, tiring 0.1, rest_every_lines 400`; mốc "hook" không đổi (37% / 34%, §11).

### 7.2 Cách tính
Cài đặt (task 2.4, `render/timeline.py`): lịch tính **theo từng dây** `d[k]` giây (tương đương tích phân `v(t)` nhưng đếm chính xác).
- `ramp`: `slow_lines` dây × `slow_seconds_per_line` → tăng tốc **theo hàm mũ của thời gian** `v(t) = v₀·e^{λt}` trong `accel_portion × T_draw` giây (thời điểm kết thúc dây thứ i: `ln(1 + λ(i+1)/v₀)/λ`) → chạy `v_cruise` (với `cruise_slowdown` < 1, tốc độ giảm theo hàm mũ của chỉ số dây từ `v_cruise` xuống `cruise_slowdown·v_cruise`: các dây đầu, vốn dựng nên hình khối khuôn mặt, đi nhanh hơn các dây làm đậm về sau; task 3.9) → `end_slow_lines` dây cuối giảm tốc đối xứng về tốc độ chậm. **Lưu ý:** spec cũ ghi `accel_portion` = 15% *số dây*; với 4000 dây, tăng tốc mũ từ 1 lên ~200 dây/s trên 600 dây tự nó mất ≥ 16 s nên video 24 s không khả thi, vì vậy đổi thành tỉ lệ *thời gian*. Mặc định `slow_seconds_per_line` đổi 1,0 → 0,25 (1,0 làm 12 dây đầu chiếm nửa video 24 s).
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

Cài đặt overlay (task 3.8, `render/compositor.py`: `Overlay`, `text_sprite`, `format_counter`):
- **Vị trí trong pipeline:** sau camera và hậu kỳ, trong toạ độ màn hình. Chữ nét, không đi theo camera, không bị vignette hay grain. Thumbnail (frame cuối) có overlay.
- **Bộ đếm:**
  - Nội dung theo `counter_format` (mặc định `Bước {step} / {total} · Đinh {pin_from} → {pin_to}`; placeholder lạ thì báo lỗi). `step` = số dây đã commit (`timeline.committed`); `pin_from → pin_to` là nhãn đinh (đánh số từ 1 như trên vành) của dây đang đan, sau dây cuối giữ dây cuối. Hàng nghìn ngăn bằng `thousands_sep` (mặc định `.`).
  - Chữ đậm 600 trên nền bo tròn `backdrop_color` / `backdrop_opacity`, đặt ở `counter_position` (6 vị trí), cách mép `margin_px`. Nếu ở cạnh dưới thì nằm trên thanh tiến độ.
- **Thanh tiến độ:** cao `bar_height_px`, sát đáy, rộng toàn khung. Rãnh mờ màu `backdrop_color`; phần đã đan màu `bar_color` × `bar_opacity`, đầu thanh tô một phần pixel nên tiến độ mượt.
- **Tiêu đề:** chữ đậm 700, giữa khung ở 7% chiều cao, hiện `title_s` giây đầu (mặc định 3 s), mờ vào và mờ ra 0,4 s.
- **Watermark:** góc dưới phải, `watermark_size_px`, độ mờ `watermark_opacity`, không có nền.
- **Font:** `overlay.font` (TTF/OTF). Nếu không đặt: Segoe UI → Roboto → Arial → DejaVu Sans, đều có dấu tiếng Việt. Màu chữ `color`.
- **Hiệu năng:** ảnh chữ (skia, khử răng cưa, premultiplied) cache theo nội dung (LRU 256), nên bộ đếm chỉ vẽ lại khi số đổi. Đo được 3,4 ms/frame (trung vị) ở 1080×1920 khi bật cả 4 thành phần.
- **`--preview`:** `scale_scene` thu nhỏ `margin_px`, các cỡ chữ và `bar_height_px`.
- Âm thanh: tiếng "tách" nhẹ mỗi lần móc đinh (random pitch ±10%); khi tốc độ cao gộp thành tiếng sột soạt liên tục; nhạc nền từ file người dùng; ghép bằng ffmpeg (§8.1).

### 8.1 Âm thanh (task 4.3, `render/audio.py`, khối `audio:` của cảnh)

- **Bật / tắt:** `audio.enabled`, mặc định tắt. Bốn preset có tay (`topdown_wood_vertical`, `topdown_wood_landscape`, `horizontal_wood`, `tilted_wood_34`) bật tiếng móc chỉ, không kèm nhạc; `minimal_bg` tắt.
  - CLI: `render --audio / --no-audio` ghi đè giá trị của cảnh; `--music file` đặt nhạc nền và bật âm thanh.
  - UI: mục **Âm thanh** ở bước 3 gồm ô bật tiếng móc chỉ, ô tải nhạc nền và thanh âm lượng nhạc (dB). Khi lưu preset cảnh, file nhạc tải lên (nằm trong thư mục tạm của Gradio) không được lưu vào preset.
- **Tiếng tách:**
  - Mỗi lần chỉ ôm đinh (`Timeline.line_end`, cùng mốc dây được commit trong hình) phát một tiếng tách.
  - Mặc định tiếng tách được tổng hợp (`synth_tick`, 45 ms: ping tắt dần 2,6 kHz + 4,1 kHz, tiếng click nhiễu lọc dải, tiếng gõ trầm 190 Hz, attack 0,8 ms), nên không cần file asset. `audio.tick_file` (mọi định dạng ffmpeg đọc được) thay cho tiếng tổng hợp.
  - Mỗi tiếng đổi cao độ ngẫu nhiên ±`pitch_jitter` (mặc định 10%) bằng cách resample, âm lượng đổi ngẫu nhiên 0,75–1. Mọi ngẫu nhiên đi qua `default_rng(audio.seed)`.
- **Khi đan nhanh:**
  - Tốc độ móc cục bộ r được đếm trong cửa sổ ±0,25 s.
  - Mỗi tiếng tách được giữ lại với xác suất min(1, `max_ticks_per_s` / r), mặc định 14 tiếng mỗi giây.
  - Tiếng sột soạt (nhiễu lọc dải 0,9–6 kHz) mờ vào theo hệ số min(1, (r − max) / max), làm mượt 0,2 s, ở mức `rustle_gain_db`.
  - Bộ giới hạn mềm (tanh) giữ đỉnh ≤ −1 dBFS.
- **Nhạc nền `audio.music`:** lặp lại cho đủ độ dài video (`music_loop`) rồi cắt đúng độ dài, áp `music_gain_db` (mặc định −14 dB), fade in `music_fade_in_s` và fade out `music_fade_out_s` ở cuối video.
- **Ghép:**
  - Sau khi encode video: track tiếng tách được ghi ra WAV 16-bit tạm, ffmpeg trộn với nhạc (`amix` không chuẩn hoá + `alimiter`), rồi mux AAC stereo (`bitrate_kbps`, `sample_rate`) vào MP4 với `-c:v copy`, nên video không bị encode lại. File tạm nằm cạnh video; xong thì thay file gốc.
  - Tốn khoảng 0,7–0,9 s cho video 24 s.
- Lúc mở đầu (tay thắt nút), quãng dừng đổi chỉ và lúc kết không có tiếng tách (chưa có SFX riêng cho các đoạn này).

## 9. Pipeline render và hiệu năng

```
init: load JSON → pins → timeline → cache static layers → mở ffmpeg pipe
for f in frames:
    t = f / fps
    commit các dây mới vào thread_surface            (skia, incremental)
    canvas = static_bg.copy()
    draw thread_surface, pins_layer, active_thread (no hands only)
    apply camera transform
    with hands (output space, camera matrix):
        knot rings, free_thread, taut_thread, support_hand + shadow, hand_shadow, hand
    apply post fx
    overlay (screen space: counter, progress bar, title, watermark)
    ffmpeg.stdin.write(canvas.tobytes())             (RGBA → yuv420p bởi ffmpeg)
close pipe → mux audio (nếu có)
```
- ffmpeg: `-f rawvideo -pix_fmt rgba -s 1080x1920 -r 30 -i - -c:v libx264 -preset veryfast -crf 19 -vf <màu> -pix_fmt yuv420p -movflags +faststart`.
  - `<màu>` = `scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv`: chuyển RGB→YUV theo **BT.709** và gắn tag đủ (matrix/primaries/transfer). Mặc định ffmpeg dùng BT.601 không tag, trình phát hiểu là BT.709 nên màu lệch. Sai số khứ hồi đo được ≤ 1/255 mỗi kênh.
  - Tìm ffmpeg: biến môi trường `STRINGART_FFMPEG`, rồi `PATH`, rồi binary của `imageio-ffmpeg`. Cài đặt: `render/encoder.py` (`VideoEncoder`, context manager; lỗi ffmpeg báo `EncoderError` kèm log, lỗi giữa chừng thì xoá file dở).
- **Mục tiêu:** ≥ 15 frame/s render ở 1080×1920 (video 24 s ≤ 1 phút).
- Chế độ `--preview`: 1/2 độ phân giải, 15 fps, không motion blur (`render.preview_scene` scale mọi kích thước px của cảnh).
- Cài đặt Level 1 (task 2.5): `stringart render` → `render.render_video`: lớp tĩnh (cache) + `ThreadCanvas` + `Timeline` + `VideoEncoder`; ghi `<tên>.mp4`, `<tên>.thumb.png` (frame cuối), `<tên>.markers.json`. Tay, tờ giấy, camera, hậu kỳ, overlay chưa render ở task 2.5 (CLI in ghi chú nếu cảnh bật chúng); đã có từ các task 2.7, 3.4–3.8, tờ giấy đã bỏ. `--alpha`, `--frames-only` chưa làm.
- **Lớp 7 khi tắt tay** (`hands.enabled: false`, giữ nguyên ở giai đoạn 3; khi bật tay xem §5.6): dây đang kéo vẽ từ đinh vừa rời tới điểm `progress` trên dây cung (cùng rasterizer/mô hình tối màu, không commit). Nhờ vậy đoạn chậm đầu video không đứng hình (đo: 0/150 frame đứng so với 122/150 khi chỉ commit dây hoàn chỉnh).
- Đầu ra thêm: `--alpha` xuất ProRes 4444 / PNG sequence trong suốt chỉ gồm khung + chỉ (để chồng vào video khác); `--frames-only` PNG sequence; thumbnail = frame cuối.

## 10. Preset cảnh

**Preset cảnh** = bộ cấu hình của bước 3 (video): bố cục khung hình, nền bàn, bàn tay người thợ, Draw Speed (cùng khung, đinh, chỉ, camera, hậu kỳ). Trong UI (task 4.1, `ui/logic.py: scene_config`) cảnh được **ghép từ các phần**: chọn một preset để nạp mọi phần, rồi thay từng phần độc lập trước khi render, và lưu cả bộ thành preset mới (`configs/scene/<tên>.yaml`, không ghi đè 5 preset có sẵn).
- **Bố cục** (`LAYOUTS`): "giữ theo preset cảnh" hoặc một trong 3 bố cục có sẵn: nhìn từ trên xuống dọc 9:16 (`topdown_wood_vertical`), nhìn từ trên xuống ngang 16:9 khung giữa (`topdown_wood_landscape`), ngang 16:9 khung lệch phải chừa chỗ chữ (`horizontal_wood`). Chọn bố cục thì lấy kích thước khung hình, tâm / đường kính / vành khung, neo vai, cuộn chỉ và cỡ tay của preset đó; các phần khác giữ nguyên. Khi nạp preset, bố cục được nhận ra theo kích thước khung hình + tâm + đường kính khung.
- **Nền bàn**: bàn gỗ (6 loại gỗ: sồi sáng, quét vôi trắng, thông mật ong, tếch, óc chó, gỗ kho cũ; vân dọc / ngang; vân gỗ sinh bằng thủ tục, file texture của preset bị bỏ để loại gỗ đã chọn hiện ra) hoặc màu trơn. Có ảnh xem trước bố cục + nền (lớp tĩnh thu nhỏ, ~0,04 s).
- **Bàn tay**: §5.8.
- **Draw Speed**: §7.1. Draw Speed lưu được **riêng** thành preset dùng lại cho mọi cảnh: `configs/scene/speed/<tên>.yaml` (khối `timing:`; thư mục con này không nằm trong danh sách preset cảnh). Chọn một preset Draw Speed thì timing của nó thay timing của preset cảnh (`timing_base`), các ô Draw Speed hiện theo nó (bảng từng đoạn nếu có) và vẫn chỉnh tiếp được. Có sẵn `tung_doan_vi_du` (25% × 0,1 s, 25% × 0,05 s, 2% × 1 s, còn lại 0,01 s, nhịp người thật).

| Preset | Mô tả |
|---|---|
| `topdown_wood_vertical` | Bố cục như video mẫu: 9:16 (1080×1920), bàn gỗ sáng, khung trắng vành kem, chỉ xanh đen, tay người thợ đi chỉ từ dưới phải (không tờ giấy), nail nude + lắc bạc + nhẫn, 24 s |
| `topdown_wood_landscape` | Bản ngang 16:9 (1920×1080): khung giữa, gỗ sồi vân ngang, tay người thợ từ dưới phải lên (không tờ giấy), nail French + vòng ngọc trai, 24 s |
| `tilted_wood_34` | Bố cục của `topdown_wood_landscape` nhìn **nghiêng 3/4** (task 5.10, §6.1): camera nghiêng 35°, fov 20°, từ phía người thợ; khung thành elip phối cảnh, tay dùng bộ sprite `tilt35` |
| `dark_studio` | Nền đen nhám, khung đen, chỉ trắng, đèn spot vignette mạnh |
| `minimal_bg` | Không tay, không giấy, nền phẳng, chỉ dây hiện dần, cho video nền thuyết trình (16:9) |
| `horizontal_wood` | 16:9 (1920×1080), khung lệch phải, chừa chỗ chữ bên trái (không tờ giấy), gỗ walnut vân ngang, tay vào từ cạnh phải, nail đỏ + kiềng vàng + nhẫn, video 30 s |

Ba preset có tay (task 3.9) dùng chung nhịp:
- `intro_s` 2 s: zoom 2,5× vào đinh đầu, tay thắt nút.
- `ramp`: 12 dây × 0,25 s → tăng tốc trong 10% thời gian vẽ → cruise giảm dần tới 0,3× (`cruise_slowdown`) → 5 dây cuối chậm lại.
- `outro_s` 3 s: quấn chốt, rút tay, ≥ 2 s khung sạch, push-in 1,06.
- Rung tay 3 px / 0,2°, vignette 0,25, grain 0,03, warmth 0,05; overlay tắt.

Test `tests/test_presets.py` kiểm tra: khung nằm trọn trong frame; neo vai, cuộn chỉ và điểm ngoài khung nằm ngoài frame; tay với tới mọi đinh; outro ≥ 2,3 s; 3 kiểu trang trí khác nhau; render `--preview` được.

## 11. Tiêu chí "hấp dẫn" để tự đánh giá
- Trong 3 giây đầu người xem hiểu "đây là tranh làm từ chỉ" (dây đầu chậm + zoom vào đinh).
- Khuôn mặt bắt đầu nhận ra được ở khoảng 30–40% thời lượng (đây là "hook"; có thể chỉnh profile tốc độ để đạt).
  - Cách đo (task 3.9): hệ số tương quan Pearson, trong vòng tròn, giữa hình đang đan dở và hình hoàn chỉnh, cả hai ở dạng sRGB blur σ = 3 px tại R ("nheo mắt"). Mốc "nhận ra được" là khi hệ số ≥ 0,5.
  - SSIM không dùng được làm thước đo: khung trống đã cho SSIM > 0,7 so với hình hoàn chỉnh.
  - Kết quả với các preset: 34–37% thời lượng (Einstein 200 đinh), 32% (Tesla 300 đinh); xem `docs/benchmarks.md`.
- Ở các dây đầu (chậm), người xem thấy rõ tay kéo chỉ và vòng qua đinh, dây hiện ra đúng lúc chỉ ôm đinh.
- Không có frame nào tay "nhảy cóc" hoặc xoay lật bất thường; dây căng luôn dính đầu ngón tay.
- Khung cuối sắc nét, giữ ≥ 2 s.
