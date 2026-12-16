# 03. Đặc tả thuật toán (Generator)

## 1. Bài toán

Cho ảnh mục tiêu `T` (độ tối mong muốn ở mỗi pixel trong hình tròn) và `N` đinh đặt đều trên đường tròn, tìm **dãy đinh** `s = [p0, p1, …, pK]` (K ≤ `max_lines`) sao cho khi căng chỉ liên tục `p0→p1→…→pK`, ảnh thu được giống `T` nhất.

Ràng buộc thực tế:
- Một sợi chỉ liên tục, mỗi bước đi từ đinh hiện tại sang đinh khác.
- `|p_{i+1} − p_i|` (khoảng cách vòng) ≥ `min_distance`.
- Không lặp lại cùng một cặp đinh quá nhiều lần (mặc định tối đa 1 lần cho mỗi cặp không thứ tự).

## 2. Tiền xử lý (`preprocess.py`)

1. Đọc ảnh, sửa hướng EXIF, chuyển RGB.
2. **Crop vuông**: vùng người dùng chọn (`--crop x,y,size`) được ưu tiên. Nếu không, `preprocess.auto_crop`:
   - `face` (mặc định): phát hiện mặt trên ảnh gốc thu nhỏ (cạnh dài 480 px), lấy mặt lớn nhất; cạnh vuông = `face_crop_scale` (mặc định 2,6) × cạnh khung mặt, tâm mặt ở 42% chiều cao (lấy cả tóc, vai); kẹp trong ảnh, tối đa bằng cạnh ngắn. Không thấy mặt: crop giữa, riêng ảnh dọc lệch lên trên (offset 25% thay vì 50%).
   - `center`: crop giữa.
   - Phát hiện mặt dùng NMS (IoU > 0,3 thì bỏ khung nhỏ hơn) và bỏ mặt có cạnh < 50% mặt lớn nhất.
   - **Thử lại khi không thấy mặt** (`find_faces`): LBP cascade khá mong manh; chỉ cần resample khác một chút là mất mặt (Einstein bản tách nền). Nếu không thấy mặt, dò lại theo thứ tự: cạnh dài 480 px, rồi 640 px; với ảnh tách nền, ở mỗi cỡ còn thử thêm bản đặt nhân vật trên nền đen (gỡ phép ghép lên nền trắng bằng alpha). Importance vùng mặt cũng vậy: dò trên ảnh R×R, rồi bản nền đen, cuối cùng chiếu mặt tìm được trên ảnh gốc vào khung crop.
   - Khi có nhiều mặt: độ tin cậy của mỗi mặt = ngưỡng `min_neighbor_number` cao nhất (4 / 8 / 16) mà mặt vẫn được phát hiện. Mặt được xếp theo độ tin cậy giảm dần (hoà thì mặt lớn hơn đứng trước); mặt có độ tin cậy dưới một nửa mặt tốt nhất bị bỏ vì là false positive (nếp áo, tóc). Ví dụ: với Newton nền trắng, LBP bắt nhầm một nếp áo to hơn mặt thật 5% (chỉ qua ngưỡng 4, mặt thật qua ngưỡng 16), khiến crop trước đây rơi vào áo.
3. Resize về `resolution × resolution` (mặc định 600; cho phép 400/600/800/1000).
4. Grayscale theo độ sáng cảm nhận (`0.299R + 0.587G + 0.114B`), tính trên giá trị sRGB.
5. Tăng tương phản **trong miền sRGB (cảm nhận)**: CLAHE (clipLimit 2.0, tile 8×8), sau đó `gamma` tuỳ chỉnh (`b ← b^gamma`, gamma > 1 làm tối). Cuối cùng mới **chuyển sang tuyến tính** (gỡ gamma sRGB, `darkness.srgb_to_linear`) để mô hình chồng chỉ đúng vật lý. (CLAHE trong miền tuyến tính sẽ dàn đều histogram ánh sáng vật lý, nên khi hiển thị ra ảnh sẽ sáng bệch.) Ảnh hiển thị (`target.png`, preview, renderer) phải mã hoá ngược bằng `darkness.linear_to_srgb`.
6. Tuỳ chọn xoá nền (rembg hoặc mask người dùng vẽ): nền thành trắng giúp chân dung "sạch".
7. Độ tối mục tiêu: `d(x) = 1 − brightness(x)` ∈ [0,1] (đảo lại nếu chế độ chỉ trắng nền đen).
8. **Mask tròn:** bán kính bằng vòng đinh (`R/2 − margin`, tâm `(R−1)/2`); ngoài vòng tròn thì `d = 0` và importance = 0.
9. **Importance map** `w(x)` (mặc định 1):
   - Vùng mặt: `w = 1 + s · G(x)`, `s = importance_strength`, `G` = max theo các mặt của Gaussian (đỉnh 1) đặt tại tâm khung mặt, σx = 0,5·w_box, σy = 0,6·h_box. Phát hiện bằng **LBP cascade có sẵn trong scikit-image** (`skimage.feature.Cascade`, mặt nhìn thẳng, cạnh tối thiểu 8% R) trên ảnh R×R trước CLAHE; không cần thêm dependency. (OpenCV 5 đã bỏ Haar `CascadeClassifier`; có thể nâng cấp lên `cv2.FaceDetectorYN` (YuNet) nếu thêm file model ONNX.) Không thấy mặt thì `w = 1`. Khung mặt lưu trong `Target.faces`.
   - **Nền sáng** (`background_weight`, mặc định 0,1; 1 = tắt):
     - Cách phát hiện: lấy mức sáng chiếm đa số trên vành vòng tròn, tính trên ảnh sRGB trước CLAHE đã làm mờ nhẹ (σ 2 px). Nền là các pixel lệch khỏi mức đó không quá 0,08, nằm trong thành phần liên thông chạm vành, sau đó morphological open. Bỏ qua nếu nền chiếm dưới 5% hoặc trên 90% vòng tròn.
     - Cách áp dụng: `w ×= 1 − (1 − background_weight) · light · core`.
       - `light` tăng tuyến tính từ 0 lên 1 khi mức nền đi từ 0,55 lên 0,8. Nền tối giữ nguyên trọng số vì chỉ phủ tới được.
       - `core` là mask nền đã erode 1,5% R rồi làm mờ 0,7% R. Một dải dọc đường viền chủ thể giữ đủ trọng số để viền sắc nét.
       - Với `invert` (chỉ trắng trên nền tối), "nền sáng" được hiểu là nền tối.
     - Lý do: chỉ chỉ làm tối được, và mọi dây nối hai phần của chủ thể đều phải băng qua nền. Nếu nền giữ đủ trọng số, sai số trên nền trắng lấn át hàm mục tiêu; solver né khuôn mặt và dừng sớm ở `no_gain`. Đổi lại, nền sẽ xám hơn trong kết quả.
     - Vùng nền lưu trong `Target.background`.
     - **Ảnh đã tách nền (PNG có alpha):** nếu file có pixel trong suốt (`load_alpha`; RGBA đục hoàn toàn coi như không có alpha), alpha được crop và resize giống ảnh. Pixel có alpha < 0,5 là nền. Mask này thay cho bước dò nền và luôn coi nền là "sáng" (`light = 1`) bất kể màu khi ghép, với hệ số `alpha_background_weight`. Ảnh vẫn được ghép lên nền trắng để làm target như trước.
       - Lợi ích so với dò nền: mask chính xác. Không lẫn áo trắng hoặc tóc sáng chạm nền trắng vào nền, không bỏ sót nền chuyển màu, có bóng hoặc có hoạ tiết.
       - Vì nền chắc chắn không quan trọng, `alpha_background_weight` mặc định thấp hơn (số đo ở `docs/benchmarks.md`).
       - **`alpha_background: light | dark`** (mặc định `light`). Với `dark`, phần nền đã tách được ghép lên nền đen thay vì trắng (gỡ phép ghép trắng bằng alpha, sau crop, trước CLAHE). Dây băng qua nền tối được "thưởng", nên solver có nhiều hướng dây hơn, và phần sáng (tóc bạc, trán, da) nổi khối trên nền. Để có hiệu ứng này, nền phải giữ một phần trọng số; trọng số = 0 thì màu nền vô nghĩa.
       - `alpha_background_weight`: `null` (mặc định) nghĩa là theo chế độ, `light` → 0 và `dark` → 0,3 (đo được: 0,3 tốt hơn 1). Đặt số cụ thể để ghi đè.
       - Chọn được qua CLI `generate --cutout-bg light|dark` và ô "Nền đã tách" trên UI.
   - **Trọng số tông** (`tone_weight`, mặc định 0,4; 0 = tắt): `w ×= max(1 − d, 0,03)^−tone_weight`, chuẩn hoá để trung bình trong vòng tròn bằng 1. Sai số bình phương tính trong miền tuyến tính, nơi cùng một khác biệt cảm nhận ở vùng sáng bị tính đắt hơn nhiều so với vùng tối. Số mũ 1,17 tương đương sai số sRGB (đo được tệ hơn); 0,4 cho MSE thấp hơn trên mọi ảnh test và face SSIM tăng hoặc giữ nguyên (`docs/benchmarks.md`, "Nền sáng").
   - Tuỳ chọn cạnh (Canny + dilate): `w += s_edge`.
   - Tuỳ chọn ảnh trọng số do người dùng vẽ hoặc upload (đen = quan trọng).

## 3. Mô hình tối màu dùng chung (quan trọng)

Mỗi sợi chỉ phủ lên pixel `x` một lượng `a(x) = α · c_L(x)`, trong đó:
- `α` = `thread_opacity` (0..1), độ che phủ của một sợi khi đi qua pixel một đoạn dài 1 px (dây ngang/dọc đi qua tâm pixel).
- `c_L(x)` ∈ [0, √2] = độ dài (px) đoạn dây L nằm trong pixel x, xấp xỉ bằng **Xiaolin Wu nhân √(1+g²)** (g = độ dốc theo trục chính). Nhờ vậy `Σ_x c_L(x)` = độ dài Euclid của dây và dây ở mọi hướng đậm như nhau (Wu chuẩn làm dây chéo 45° nhạt hơn ~29%). Giá trị lớn nhất √2 ở pixel mà đường chéo đi qua tâm.
- Luôn kẹp `a(x) = min(α · c_L(x), 1)` để `B` không âm khi α lớn.

Độ sáng canvas sau khi có các dây `L1…Lk`: `B(x) = Π_i (1 − min(α · c_Li(x), 1))`, độ tối `D(x) = 1 − B(x)`.

→ Chồng chỉ **bão hoà tự nhiên** (không bao giờ quá đen), giống ảnh thật và giống **chính xác** cách renderer (04) vẽ: alpha-blend màu chỉ lên nền với opacity α.

**Liên hệ với tham số UI:**
- `line_weight` (0–255) = `round(α · 255)`; mặc định 46 (α ≈ 0.18).
- Gợi ý α theo vật lý: `α ≈ thread_width_mm / board_diameter_mm × resolution`. Ví dụ chỉ 0,15 mm, khung 500 mm, R = 600 cho α ≈ 0,18. Cho phép người dùng chỉnh tay (thị giác ở khoảng cách xa khác với tính toán).

### 3.1 Điểm tiếp xúc đinh (`pin_contact`, mặc định `tangent`)
Dây thật không đi qua tâm đinh mà **quấn mặt ngoài thân đinh** (⌀ `board.pin_diameter_mm`, mặc định 1,5 mm). Với chuỗi A → B → C, dây đến B chạm sườn đinh lệch `r` vuông góc với dây, về phía ngoài lòng chữ V; dây rời B lệch `r` về phía ngược hướng dây đến. Đầu dây đầu tiên và cuối cùng ở tâm đinh. Quy tắc là hàm dùng chung `geometry.lines.tangent_endpoints` (renderer video dùng cùng hàm, docs/04 §3.2); `raster_ends` sắp đầu dây cho rasterize giống `chord` (đinh index nhỏ trước), nên `r = 0` cho kết quả y hệt mô hình tâm đinh.
- Bán kính trên lưới làm việc: `r = pin_diameter_mm / diameter_mm · (R/2 − margin)` (`GeneratorConfig.pin_radius_px`, `greedy.contact_radius`); 200 đinh, khung 500 mm, R = 600 cho r ≈ 0,9 px.
- Dùng ở: preview / ảnh so sánh / metrics (`render_brightness(..., pin_radius)`, `render_preview(..., pin_radius)`), greedy (§4.3), canvas cuối của refine / v2 (§5). `pin_contact: center` trả về mô hình cũ (dây nối tâm đinh).
- **Vì sao** (task "vân xoáy đồng tâm", `benchmarks.md`): với tâm đinh, khoảng cách từ dây (i, i+k) tới tâm khung chỉ nhận các giá trị rời rạc `p_k = R·|cos(πk/N)|`, gần tâm cách nhau ≈ πR/N (≈ 4 mm trên khung 500 mm, 200 đinh). Khi vùng mặt ở giữa khung cần nhiều dây, thuật toán dùng gần hết các góc xoay của cùng một lớp dây, nên các dây tiếp xúc cùng một vòng tròn và hiện thành **vân tròn đồng tâm** (caustic) trên preview. Dây thật lệch ±r theo chiều quấn nên các vòng này bị phá. Mô hình tâm đinh vì vậy vẽ ra vân mà khung thật không có, và số đo SSIM cũ lạc quan hơn thực tế.
- Giới hạn còn lại: trong bán kính ≈ 4% R quanh tâm chỉ có 3–5 lớp dây gần đường kính đi qua, nên vẫn còn một "nút" hình sao nhỏ; giảm trọng số / độ tối ở tâm làm nút rõ hơn (ít dây, hình sao thưa hơn), tăng số đinh (300) mới làm nhỏ đi.

### 3.2 Nhiều màu chỉ: mô hình lọc màu (task 5.12, 09 §C.2)
Mỗi kênh linear RGB có độ truyền sáng riêng: `T_ch(x) = Π_j (1 − min(α·c_j(x), 1) · s_j,ch)`, với độ lọc `s_ch = 1 − màu chỉ_ch` (linear). Mặt khung nhìn qua lớp chỉ: `lin_ch = bg_ch · T_ch`. Chỉ màu như một lớp kính màu: không phụ thuộc thứ tự, tuyến tính trong miền log theo từng kênh (dùng lại hạ tầng phần 5).
- Cài đặt (`darkness.py`): `filter_strength(color)`, `apply_filter_coverage` (numba, tại chỗ trên mảng (3, R·R)), `render_transmission(pins_xy, [(sequence, color | strength), …], R, α, pin_radius)` (rasterize bằng `raster_ends` như `render_brightness`, có điểm tiếp xúc §3.1), `compose_filter_rgb(T, background)`.
- **Đơn sắc là trường hợp riêng:** chỉ đen có `s = (1, 1, 1)` nên `1 − a·1.0 = 1 − a` chính xác, mỗi kênh của `T` **trùng từng bit** với `render_brightness`, và `compose_filter_rgb` trùng từng bit với `compose_rgb(B, "#000000", bg)` (được kiểm thử). Pipeline đơn sắc v1 giữ nguyên: một độ phủ `B` và màu chỉ trộn lúc tô màu (`compose_rgb`, kiểu "over"); với chỉ đen hai cách là một.
- **Chỉ nền sáng** (09 §E.3): mô hình chỉ làm tối được mặt khung. `check_light_background` từ chối nền có độ sáng tương đối (Rec. 709, linear) < `MIN_FILTER_BACKGROUND_LUMINANCE` = 0,5 (khoảng sRGB #bcbcbc), với thông báo rõ. Config: `thread.colors` (palette, solver dùng từ 5.14) khác rỗng mà nền quá tối thì `GeneratorConfig` báo lỗi; đơn sắc vẫn cho nền tối (chỉ trắng, `preprocess.invert`).
- Tốc độ (200 đinh, 4000 dây, R = 600): `render_brightness` 7 ms, `render_transmission` 14 ms (1 hay 3 màu như nhau).
- **Mục tiêu màu và nền (cùng chiến lược với đơn sắc, §2):** khi `thread.colors` khác rỗng, `preprocess` thêm `Target.color` (linear RGB, cùng crop, cùng đường cong tông: mỗi pixel nhân tỉ lệ `processed_brightness / luma`, nên CLAHE / gamma tác động độ sáng mà giữ sắc độ). `filter_target(target, background)` cho độ truyền sáng mục tiêu `clip(color / bg, 0, 1)` (chỉ không làm sáng được khung), 1 ngoài vòng tròn. **Bản đồ importance dùng chung, trùng từng bit với đơn sắc** (mặt, nền đã tách theo alpha, nền sáng liền vành không có alpha `background_weight` 0,1, trọng số tông):
  - PNG được bảo đảm đã tách nền: nền đã tách có importance thấp (`alpha_background: light` → 0, `dark` → 0,3), nên solver màu không tốn dây cho nền và chấp nhận nền **lệch màu, lệch độ đậm nhạt giữa các vùng**. Chi tiết nhân vật (mặt, tóc, quần áo) được ưu tiên.
  - `light`: nền đã tách ghép lên trắng, mục tiêu là mặt khung trần (T = 1); `dark`: ghép lên đen, mục tiêu T ≈ 0 với trọng số 0,3 (làm nhân vật sáng màu nổi khối).
  - Màu gốc của vùng nền trong file (phần alpha = 0) không bao giờ được dùng.

### 3.3 Palette chỉ màu (`palette.py`, task 5.13)
- **Từ điển** `THREAD_COLORS`: 24 màu chỉ có tên (gần các màu DMC thông dụng: đen, xám, nâu, da, đỏ, cam, vàng, xanh lá, xanh dương, navy, tím, hồng, …). **Không có trắng**: mặt khung sáng đã là trắng, chỉ trắng không làm gì trong mô hình lọc màu.
- **Thủ công** `manual_palette(["black", "dark-red", "#1f4fbf"])`: tên (không phân biệt hoa thường, `-`/khoảng trắng như `_`) hoặc `#rrggbb`; tên lạ hay màu lặp báo lỗi.
- **Tự động** `auto_palette(target, background, k=4)` (cần `Target.color`: `preprocess(..., with_color=True)`), làm việc ở 192 px:
  1. **Histogram:** mỗi pixel bỏ phiếu cho màu chỉ có đoạn thẳng `1 → c` (mọi mức phủ của chỉ đó trong mô hình lọc màu) đi gần độ truyền sáng của nó nhất; trọng số = importance × độ tối (pixel sáng không cần chỉ). Lấy 8 màu nhiều phiếu nhất (ngoài đen).
  2. **Lỗi dithering:** với **đen + mọi tổ hợp k − 1** trong 8 màu đó, dither Floyd–Steinberg (numba, trên độ truyền sáng linear) ảnh mục tiêu vào {mặt khung, các chỉ ở độ phủ tối đa}, blur σ 1,5 px, so với mục tiêu bằng **CIEDE2000 trung bình có trọng số importance** trên màu nhìn thấy `bg · T` (CIELAB). Tổ hợp lỗi nhỏ nhất thắng (`Palette.error`).
  - Palette tự động **luôn có đen**. Không dùng k-means (cho màu trung bình, không phải màu thật sự có trong ảnh, 09 §C.1). Không ngẫu nhiên: duyệt cả ảnh nhỏ thay cho các mảng ngẫu nhiên.
  - **Nền:** histogram và lỗi dithering đều nhân importance, nên nền đã tách (importance 0 ở `light`, 0,3 ở `dark` nhưng mục tiêu là đen) và nền sáng liền vành không kéo palette; màu gốc của vùng nền trong file không bao giờ được xét (§3.2).
- **Xem trước:** `dither_preview(target, palette, background)` (ảnh dither như nhìn trên khung), `target_preview_rgb`, `swatches`. CLI `stringart palette IMAGE [-k 4 | --colors black,red,…] [--cutout-bg dark] [-o DIR]` in palette (kèm dòng `thread.colors: [...]` để dán vào config) và ghi `name.palette.png` (mục tiêu | dither | dải màu); nền khung tối bị từ chối (§3.2).
- Thời gian (Edison, 600 px): k = 3: 0,6 s; 4: 1,3 s; 5: 2,4 s.

### 3.4 Solver nhiều màu (`multicolor.py`, task 5.14)
- **Mục tiêu:** `E = Σ_x Σ_ch w_ch(x)·(T_ch(x) − T*_ch(x))²` trên độ truyền sáng linear, `T* = filter_target` (§3.2). Mặc định `w_ch = importance` của `preprocess` cho cả 3 kênh: **cùng chiến lược nền với đơn sắc** (nền đã tách 0 / 0,3, nền sáng 0,1, mặt, trọng số tông), nên nền có thể lệch màu, lệch độ đậm nhạt. Với một chỉ đen trên khung trắng, đây là mục tiêu của greedy v1 (nhân 3).
- **Gain** của dây màu k tại pixel x: `δ_ch = T_ch · min(α·c, 1) · s_k,ch`, `gain = Σ w_ch · δ_ch · (2(T_ch − T*_ch) − δ_ch)` (kernel numba `color_gain`; tổng gain = độ giảm E, được kiểm thử với `pin_contact: center`).
- **Mỗi màu một sợi liên tục:** mỗi màu giữ đinh hiện tại (bắt đầu `start_pin`, rồi rải đều quanh vòng), lịch sử đinh (`history_window`) và các cặp đã dùng riêng; mỗi bước đánh giá song song ứng viên của mọi màu (`prange` trên K × N) và căng dây (màu, đinh) có gain lớn nhất. Điểm tiếp xúc §3.1 như greedy v1 (sườn rời biết trước, sườn đến dời khi màu đó chọn đinh kế tiếp; canvas cuối dựng lại bằng `render_transmission`). Dừng: `max_lines` (tổng mọi màu) hoặc `patience`, bỏ các dây cuối không cải thiện.
- **Kết quả** `MulticolorResult`: `colors`, `sequences` (chuỗi 0-based mỗi màu), `steps` (màu của từng bước, thứ tự căng, dùng cho schema v2 ở 5.15), `gains`, `transmission`. `render_multicolor(result, cfg, size, lines=n)` vẽ n bước đầu; `multicolor_preview` ra ảnh RGB. Chưa có refine trên mô hình màu (tuỳ chọn sau).
- **Số đo** (`metrics.compute_color_metrics`): ΔE00 trung bình **có trọng số importance** (vùng nhân vật) giữa kết quả và mục tiêu, cả hai là màu nhìn thấy `bg·T` đã sRGB + blur σ 1,25 px rồi sang CIELAB; SSIM trên L* trong vòng tròn và trong khung mặt.
- Tuỳ chọn `channel_tone` (thay hệ số tông theo độ sáng bằng hệ số theo từng kênh của mục tiêu màu): đo khác rất ít (face SSIM L* +0,001–0,01, ΔE00 +0,2), nên mặc định tắt.
- **Pipeline:** `generate` dùng solver này khi `thread.colors` có màu (CLI `generate --colors black,red,#e8b48f`, tên chỉ hoặc hex như lệnh `palette`, hoặc `--colors auto` / `auto:K` = palette tự động K màu qua `palette.palette_for_image`); `algorithm` / `refine` không áp dụng. Xuất schema v2 (§3.5, 02 §4).
- **Tham số:** ảnh màu cần nhiều dây mảnh hơn đơn sắc: `line_weight` 30 / 8000 dây cho SSIM L* +0,03–0,06 và face +0,03 so với 46 / 6000, đổi lại ΔE00 +1 (ít chỉ hơn nên nhạt hơn); preset màu `configs/generator/color_400.yaml` (task 5.17): 400 đinh, 8000 dây × `line_weight` 26, `multicolor.parts` 2; so với 6500 × 32 trên 3 chân dung đã tách nền: SSIM L* +0,014–0,021, face +0,012–0,016, ΔE00 như nhau; 10000 × 20 sắc hơn nữa nhưng ΔE00 +0,3–0,5 và tốn chỉ hơn (`benchmarks.md`).

### 3.5 Thứ tự đan theo phần màu (`multicolor.stringing_order`, task 5.15)
- Mô hình lọc màu không phụ thuộc thứ tự, nên thứ tự chỉ phục vụ video và cách làm thật; đường đi mỗi màu giữ nguyên (ảnh cuối trùng từng bit với canvas của solver, có test).
- Mỗi màu k chia đường đi thành `p_k = clamp(lines_k // multicolor.min_part_lines, 1, multicolor.parts)` phần liên tục dài gần bằng nhau (mặc định tối đa 4 phần, mỗi phần ≥ 60 dây); màu không có dây bị bỏ khỏi file.
- Phần j của màu k vào vòng `⌊j·P / p_k⌋` (P = max p_k), nên mọi màu rải đều suốt quá trình; trong một vòng, màu sáng trước, tối sau (độ sáng tương đối giảm dần), đen thường đóng vòng và nằm trên cùng.
- Kết quả là danh sách `(thread, start, end)` = `order` của schema v2 (02 §4).

## 4. Thuật toán v1: Greedy cải tiến (`greedy.py`)

### 4.1 Hình học
- Đinh i (0-based): `θ_i = start_angle + dir · 2π·i/N`, toạ độ `(cx + r·cosθ, cy − r·sinθ)` với `r = R/2 − margin` (margin ≈ 1px).
- Rasterize đường `i→j` bằng **Xiaolin Wu** (nhân √(1+g²), xem §3) cho ra danh sách `(pixel_index, coverage)`; quy ước toạ độ nguyên là tâm pixel, `pixel_index = y·R + x`; dây (i,j) và (j,i) cho kết quả giống hệt nhau.
- Hai chế độ:
  - **On-the-fly** (mặc định, numba): mỗi bước tính lại pixel của ≤ N ứng viên. Đơn giản, không tốn RAM.
  - **Cache CSR** (tối ưu): precompute mọi cặp `i<j`, lưu `cache/lines_N{N}_R{R}_{hash}.npz` (hash của toạ độ đinh, vì cặp (i,j) phụ thuộc `start_angle`/`direction`) gồm `offsets(int64)`, `idx(uint32)`, `cov(uint8)` với `cov = round(c · 255/√2)`. Đo thực tế (Wu cho ~2 pixel mỗi cột): N=200/R=600 ≈ 690 px/dây, 69 MB; N=300/R=600 155 MB; N=300/R=800 207 MB; build < 0,2 s. Bật cho N ≤ 300.

### 4.2 Hàm điểm
Gọi `r(x) = d(x) − D(x)` là phần tối còn thiếu. Thêm dây L làm tối thêm `Δ(x) = B(x) · α · c_L(x)`.
Độ giảm sai số có trọng số:

```
gain(L) = Σ_{x∈L} w(x) · [ r(x)² − (r(x) − Δ(x))² ]
        = Σ_{x∈L} w(x) · Δ(x) · (2·r(x) − Δ(x))
```

- Dây qua vùng đã đủ tối (`r < Δ/2`) cho đóng góp âm, nên bị phạt tự nhiên.
- Tuỳ chọn `score_mode`:
  - `sum` (mặc định): như trên, ưu tiên dây dài đi qua nhiều vùng tối.
  - `mean`: chia cho độ dài dây, ưu tiên chi tiết nhỏ (dùng ở giai đoạn cuối, xem 4.4).
- Chế độ "classic" để so sánh với các repo khác: `gain = Σ max(err(x),0)`, sau đó `err -= weight` dọc dây.

### 4.3 Vòng lặp
```
current = start_pin (mặc định 0)
history = deque(maxlen=recent_pins_window)
used_pairs = set()
for step in range(max_lines):
    candidates = [j for j in range(N)
                  if ring_dist(current, j) >= min_distance
                  and j not in history
                  and pair(current, j) not in used_pairs]
    if random_sample > 0: candidates = rng.choice(candidates, random_sample)
    best_j, best_gain = argmax_j gain(line(current, j))       # numba, song song hoá bằng prange
    if best_gain <= 0:
        no_gain += 1
        if stop_when_no_gain and no_gain >= patience: break
        # thoát kẹt: nhảy sang dây có gain ít âm nhất (vẫn phải nối liên tục)
    apply(line(current, best_j))          # cập nhật B(x) và r(x) dọc dây
    sequence.append(best_j); history.append(current); used_pairs.add(pair)
    current = best_j
```

Ghi chú cài đặt (task 1.5):
- Vòng ngoài viết bằng Python (lọc ứng viên, lấy mẫu `rng.choice(..., replace=False)`, callback tiến độ); gain của mọi ứng viên tính song song bằng kernel numba `prange`, rasterize on-the-fly, mỗi ứng viên một buffer riêng nên kết quả deterministic. Hoà gain chọn đinh có index nhỏ nhất.
- `history` = các đinh đã **rời đi** trong `window` bước gần nhất, `window = min(recent_pins_window, N // 10)` (4.4.1 luôn bật).
- `no_gain` đếm số bước **liên tiếp** gain ≤ 0 (reset khi gain > 0). Khi dừng vì `patience`, các dây cuối có gain ≤ 0 bị **cắt bỏ** (chúng chỉ làm tăng sai số), canvas được dựng lại từ phần còn giữ.
- Tổng gain các dây = độ giảm sai số có trọng số `Σ w·(d − D)²` (được kiểm thử với `pin_contact: center`).
- `pin_contact: tangent` (§3.1): ứng viên `current → j` được đánh giá từ điểm rời sườn đinh `current` (biết từ đinh trước và j) tới **tâm** đinh j (sườn đến của j chỉ biết khi chọn đinh kế tiếp). Khi đã chọn j, đầu đến của dây trước được dời sang đúng sườn (gỡ dây cũ bằng phép chia `B /= 1 − a`, chính xác khi `α·√2 < 1`; nếu không thì bỏ qua bước dời). Cuối cùng canvas được dựng lại chính xác từ chuỗi bằng `render_brightness`. Gain ghi lại vì thế lệch nhẹ so với độ giảm sai số thật.

### 4.4 Cải tiến (bật/tắt bằng cấu hình, đo bằng metrics)
1. **Lịch sử đinh tự co lại** khi N nhỏ (giống String Studio): `window = min(recent_pins_window, N // 10)`.
2. **Hai pha** (`score_mode: two_phase`): `two_phase_split·max_lines` bước đầu (mặc định 80%) dùng `sum` (dựng khối), phần còn lại dùng `mean` (chi tiết mắt, môi). Khi chuyển pha, bộ đếm `patience` reset. Đo trên astronaut (task 1.8): hiệu quả không đáng kể (±0,01 SSIM vùng mặt), nên mặc định vẫn là `sum`.
3. **Supersampling khi đánh giá:** tối ưu trên ảnh R, nhưng đánh giá chất lượng bằng cách render 2–3×R rồi downsample (ý tưởng Birsak 2018).
4. **Lookahead 2 bước** (tuỳ chọn, chậm hơn ~N lần, chỉ xét top-k=8 ứng viên).
5. **Pin sides:** đã thay bằng §3.1: chiều quấn suy ra từ chuỗi (quấn mặt ngoài chữ V, như renderer), không cần xuất `cw/ccw`. Thử nghiệm cho chọn tự do sườn đến (2N móc) cũng xoá vân như §3.1 nhưng không tốt hơn rõ rệt.

### 4.5 Điều kiện dừng
- Đạt `max_lines`, hoặc
- `patience` (mặc định 50) bước liên tiếp gain ≤ 0, hoặc
- (tuỳ chọn) độ dài chỉ vượt `max_thread_length_m`.

### 4.5.1 Số đinh tuỳ ý (60–600)
`num_pins` nhận 3–600. **Giới hạn trên 600 đinh** (`config.MAX_PINS`, quyết định của người dùng 2026-12-14): trên 600 đinh không hỗ trợ, không đánh giá và không test; config báo lỗi.
- Thuật toán tự nó không phụ thuộc N; các số đo 800 / 1000 đinh trước đây trong `benchmarks.md` chỉ còn là số liệu lịch sử. Preset chỉ có 200–400 đinh; với số đinh khác, `config.recommended_generator_params(N)` gợi ý các tham số còn lại (ở `resolution` 600):
- `max_lines = 4500 + 10·(N − 200)` (làm tròn trăm, ≥ 1500): khớp preset 200 (4500) và 400 (6500).
- `line_weight` nội suy theo N: 100 → 44, 200 → 40, 400 → 32, 600 → 28 (đinh dày thì sợi nhạt hơn).
- `min_distance = round(0,075·N)` (preset: 15/200, 30/400).
- Giữ `resolution` 600: đo trên 3 ảnh, R 800/1000 cho SSIM thấp hơn (độ đậm `line_weight` tính theo pixel) và chậm hơn 1,5–3×.
- CLI: `--pins N` khác số đinh của config thì các tham số không ghi rõ (`--max-lines`, `--line-weight`, `--min-distance`) theo gợi ý (in ghi chú). UI: kéo "Số đinh" thì 3 thanh trượt kia nhảy về gợi ý, vẫn chỉnh tay được.
- Ràng buộc vật lý: khe giữa hai đinh = π·`board.diameter_mm`/N − `pin_diameter_mm`. Khi khe < đường kính đinh, CLI cảnh báo và UI gợi ý đường kính khung tối thiểu (`min_board_diameter_mm`); ví dụ 600 đinh ⌀1,5 mm cần khung ≥ 580 mm (khung 500 mm chỉ còn khe 1,12 mm).
- Đo (`docs/benchmarks.md`): SSIM trung bình 3 ảnh 0,547 (400 đinh) → 0,586 (600 đinh); thời gian 5 → 7 s mỗi ảnh.

### 4.6 Mục tiêu hiệu năng
| Cấu hình | Mục tiêu (laptop 4–8 core) |
|---|---|
| N=200, 4000 dây, R=600 | ≤ 10 s |
| N=300, 5000 dây, R=800 | ≤ 30 s |
| N=400, 6000 dây, R=1000 | ≤ 90 s |

Lần chạy đầu tiên chậm hơn vài giây do numba compile (dùng `cache=True`).

## 5. Thuật toán v2: Tối ưu tuyến tính (`linear.py`), giai đoạn nghiên cứu

> Cập nhật 2026-12-13: thiết kế chi tiết sau nghiên cứu nằm ở `09-advanced-plan.md` §0, §A. Điểm thay đổi so với phác thảo dưới đây: dùng miền log (khớp chính xác mô hình nhân); solver chính projected gradient / FISTA tự viết bằng numba, ma trận lưu bằng `scipy.sparse` (scipy là dependency chính), LSMR chỉ làm mốc so sánh; bước tinh chỉnh thêm / bỏ dây tách thành `refine.py` dùng chung với greedy; Euler ghép đỉnh lẻ bằng dây cầu nối thật có chi phí Δlỗi (không dùng cầu nối đi vòng ngoài vành).

Theo ý tưởng của Roy Hachnochi (tự cài đặt lại, **không copy code AGPL-3.0**):

1. Xây ma trận thưa `A` (pixels × tất cả dây), cột j = coverage của dây j × α (mô hình cộng, đủ tốt khi độ phân giải thấp; hoặc tuyến tính hoá trong miền `−log(1−D)`, khi đó tích thành tổng: `−log B = Σ −log(1−α c)`; **đây là cách biến mô hình nhân thành tuyến tính chính xác**).
2. Giải `min ‖W^{1/2}(A x − b)‖²` với `0 ≤ x ≤ 1` (`scipy.optimize.lsq_linear`, hoặc projected gradient trên GPU nếu có).
3. Nhị phân hoá: chọn top-K theo x, sau đó **local search** (thử bỏ/thêm dây, nhận nếu giảm lỗi).
4. **Nối thành đường liên tục:** các dây được chọn tạo đa đồ thị trên N đỉnh. Ghép các đỉnh bậc lẻ bằng các dây "cầu nối" rẻ nhất (gain ít âm nhất), sau đó tìm **Eulerian path** (Hierholzer). Ghi số dây cầu nối thêm vào `stats`.
5. So sánh với greedy theo MSE/SSIM và đánh giá bằng mắt (benchmark ở roadmap giai đoạn 4).

Cài đặt task 5.1 (`generator/linear.py`, config `linear:`):
- **Ứng viên** (`candidate_pairs`): mọi cặp đinh i < j có khoảng cách vòng ≥ `min_distance` (cùng luật với greedy), theo thứ tự tam giác trên. Tỉa bằng một tập ngẫu nhiên có seed (`linear.max_candidates` > 0, seed = `seed` của config), hoặc truyền danh sách dây sẵn (`include`, dành cho cách thô-rồi-tinh).
- **Ma trận** (`build_line_matrix` → `LineMatrix`): cột j = dây j, phần tử `w_ij = −log(1 − min(thread_cover(α, c_ij), 1 − 1e-7))`, với `c_ij` lấy từ cùng rasterizer Xiaolin Wu (`geometry.lines.chord`) và `thread_cover` của mô hình tối màu dùng chung. Như vậy `B = exp(−A'x)`, x = số lần mỗi dây được giăng.
  - Lưu `scipy.sparse.csc_array`: giá trị float32, chỉ số int32 (int64 khi vượt 2³¹ phần tử), chỉ số hàng sắp xếp trong mỗi cột.
  - Dựng bằng numba hai lượt: đếm, rồi điền song song (`prange`) thẳng vào mảng đích, nên bộ nhớ đỉnh ≈ kích thước ma trận.
- **Bộ nhớ:** `estimate_nnz` (≈ 2 pixel mỗi bước theo trục chính của dây) + `estimate_bytes` chạy trước khi dựng. Vượt `linear.memory_limit_mb` (mặc định 2048) thì báo `MemoryError` kèm gợi ý (tăng `min_distance`, đặt `max_candidates`, giảm độ phân giải).
- **Đích:** `log_target(d, eps) = −log(max(1 − d, linear.log_eps))`, mặc định eps 1e-3. `matrix_for_config(cfg, target)` đặt đinh y như greedy (`pin_positions_for_image`, `PIN_MARGIN_PX`).
- **Đo** (600 px, preset portrait, xem `benchmarks.md`):

  | Số đinh | Ma trận | Dựng |
  |---|---|---|
  | 200 | 102 MB | 0,44 s |
  | 300 | 230 MB | 1,0 s |
  | 400 | 409 MB | 2,5 s |
  | 600 (tối đa) | ước lượng 0,9 GB, dưới giới hạn mặc định 2048 MB | |

  Trên chuỗi greedy thật (Tesla, 4000 dây), `exp(−A'x)` lệch `render_brightness` tối đa 1,4e-8.

Cài đặt task 5.2 (giải nới lỏng, `generator/linear.py`):
- **Bài toán:** `min f(x) = ½ Σ_i w_i (A'x − t)_i²`, với `0 ≤ x ≤ upper` (mặc định 1: mỗi dây dùng tối đa một lần như greedy). `w` = importance map (0 ngoài vòng tròn), `t = log_target`.
- **Phép nhân ma trận:** kernel numba song song trên CSC, dùng chung mảng với `scipy.sparse`, không copy.
  - `A'x`: chia cột thành `numba.get_num_threads()` khối, mỗi khối cộng vào bộ đệm riêng rồi gộp, để tránh tranh chấp ghi.
  - `A'ᵀr`: song song theo cột.
  - Số luồng truyền vào kernel như một tham số, để numba cache được bản biên dịch.
- **Hằng số Lipschitz** `L = ‖W^{1/2}A'‖²`: power iteration 30 vòng từ vector dương có seed, nhân thêm 2%. Bước = 1/L.
- **FISTA có restart đơn điệu** (`solve_relaxed`):
  - `A'y` lấy bằng tổ hợp `A'x_k`, `A'x_{k−1}` đã có, nên mỗi vòng chỉ 2 phép nhân ma trận.
  - Nếu bước FISTA làm f tăng: bỏ bước đó, reset momentum, đi một bước gradient chiếu từ x_k (với bước 1/L không làm f tăng). Lịch sử f vì vậy không bao giờ tăng.
  - Dừng khi đủ `linear.max_iter` (300) hoặc khi f giảm tương đối < `linear.tol` (1e-6) sau 10 vòng. Có `x0` để khởi động ấm và `callback(k, f)` để báo tiến độ.
- **Mốc so sánh** `lsmr_baseline`: `scipy.sparse.linalg.lsmr` trên `(W^{1/2}A', W^{1/2}t)`, không ràng buộc, tối đa 500 vòng (mặc định min(m, n) vòng mất hàng chục phút), rồi cắt về [0, upper].
- **Đo** (`benchmarks.md`, Tesla / Einstein, preset portrait):
  - 200 đinh: 80–89 vòng, 4,5 s; f thấp hơn LSMR đã cắt 6–10%.
  - 400 đinh: 238 vòng, 19 s, f bằng 21% của LSMR đã cắt.
  - 600 đinh: chạm 300 vòng, 31 s, f bằng 4% của LSMR đã cắt. Cắt nghiệm không ràng buộc về [0, 1] hỏng rất nặng khi nhiều đinh.
  - Lịch sử f giảm đơn điệu ở mọi lần chạy, không cần restart.
- **Nhận xét cho 5.3:** nghiệm nới lỏng có Σx ≈ 6300–9800, nhiều hơn `max_lines` (4500–8500), và 18–31% số dây có 0 < x < 1. Bước nhị phân hoá phải chọn K dây và tinh chỉnh trên mô hình nhân chính xác.

Cài đặt task 5.3 (`generator/refine.py`, config `refine:`):
- **Biến:** tập dây x (số lần giăng mỗi cột của `LineMatrix`), không phải đường đi; đường đi liên tục dựng lại ở `euler.py` (5.4).
- **Hàm mục tiêu:** đúng hàm của greedy, `E = Σ w (d − (1 − B))²`, với `B = exp(−A'x)` (mô hình nhân chính xác, không phải lỗi miền log của 5.2).
- **Δ chính xác của một bước:** kernel numba duyệt cột của dây, dùng `B` đã cache: thêm dây nhân `B` với `e^{−w}`, bỏ dây nhân với `e^{w}`. Trạng thái giữ cả `A'x` lẫn `B`, cập nhật tại pixel của dây, nên không trôi số khi thêm / bỏ nhiều lần.
- **`binarize`:** sắp dây theo x giảm dần, tính lỗi chính xác của mọi tiền tố trong một lượt, chọn tiền tố lỗi nhỏ nhất với K ≤ `max_lines` (top-K, K chọn theo đường cong lỗi).
- **`refine`:** lặp các vòng, mỗi vòng ba pha:
  1. **bỏ:** mọi dây mà bỏ đi thì lỗi giảm;
  2. **thêm:** khi còn dưới `max_lines` dây, thêm dây làm lỗi giảm (tối đa `upper` lần mỗi dây, mặc định 1);
  3. **đổi** (giữ số dây): thử `refine.swap_candidates` (2000) dây thêm tốt nhất; thêm thử một dây, rồi tính lại chính xác Δ bỏ của `refine.swap_pool` (64) dây "dễ bỏ nhất" đã xếp hạng đầu vòng, giữ cặp nếu tổng Δ < 0, không thì hoàn tác.
  - Ứng viên xếp hạng bằng Δ tính song song trên canvas hiện tại, nhưng mỗi bước được **tính lại Δ chính xác ngay trước khi áp**, nên lỗi không bao giờ tăng.
  - Dừng khi một vòng không đổi gì (`converged`), hết `refine.max_rounds` (20) hoặc hết `refine.time_budget_s` (60 s).
  - Bản đầu đánh giá lại toàn bộ K dây cho mỗi lần đổi: 43 s cho 20 vòng; dùng nhóm 64 dây: 13 s, chất lượng gần như như nhau.
- **`refine_sequence`:** áp cho output greedy v1; ngân sách mặc định = số dây của greedy, `upper` = số lần lặp lớn nhất của một dây trong chuỗi.
- **Đo** (`benchmarks.md`, 8 ảnh 200 đinh, 3 ảnh 400 đinh, áp lên greedy v1):
  - Lỗi có trọng số giảm 1,0–2,4% (200 đinh) và 3,8–8,1% (400 đinh).
  - SSIM +0,001…+0,009; SSIM vùng mặt +0,004…+0,022. MSE (đã làm mờ) gần như không đổi, có ảnh tăng nhẹ 0,0003, vì hàm mục tiêu là lỗi không làm mờ.
  - Thời gian 10–17 s (20 vòng), so với 1–3 s của greedy.
  - Chuỗi nhị phân hoá thuần từ nghiệm nới lỏng (Tesla 200) có lỗi 28.003, tệ hơn greedy (16.689), đúng như Birsak; sau `refine` còn 16.376, SSIM 0,534 / mặt 0,622, ngang greedy + refine. So sánh đầy đủ ở 5.5.

Cài đặt task 5.4 (`generator/euler.py`):
- **Điều kiện một sợi:** tập dây là đa đồ thị trên các đinh; đi được một sợi liên tục khi và chỉ khi đồ thị liên thông và có ≤ 2 đinh bậc lẻ (đường Euler).
- **Dây cầu nối** (`plan_bridges`): dây thật trên mặt tranh, chỉ lấy trong tập ứng viên (giữ `min_distance`), chi phí = Δlỗi chính xác khi thêm dây đó vào canvas hiện tại (kernel của `refine.py`). Lặp tới khi liên thông và còn ≤ 2 đinh lẻ:
  1. **Ghép đinh lẻ:** sắp mọi cặp đinh lẻ theo chi phí, ghép tham lam tới khi còn 2 đinh (hai đầu sợi). Nếu các đinh còn lại gần nhau tới mức không có dây hợp lệ giữa chúng, đổi cặp với một cặp đã ghép (2-opt, giữ số cầu nối); chỉ khi vẫn không được mới đi vòng qua một đinh trung gian (+1 cầu nối).
  2. **Nối thành phần:** dây rẻ nhất từ một đinh lẻ (không có thì từ đinh bất kỳ) sang đinh của thành phần khác; số đinh lẻ giữ nguyên (hoặc thành 2).
  - Vì vậy số cầu nối ≤ số đinh lẻ / 2 + số thành phần.
- **Hierholzer** (`hierholzer`): bản lặp trên danh sách kề, bắt đầu ở một đinh lẻ (ưu tiên `start_pin` nếu hợp lệ). Mọi dây, kể cả cầu nối, được đi đúng một lần.
- **`euler_path(lm, x, …)`** trả về chuỗi đinh 0-based, x đã gồm cầu nối, danh sách cầu nối, số đinh lẻ / thành phần ban đầu và lỗi trước / sau. Chuỗi render bằng `render_brightness` khớp `exp(−A'x)`.
- **Đo** (`benchmarks.md`, greedy → refine → euler trên 8 ảnh 200 đinh và 3 ảnh 400 đinh, thêm v2 trên 2 ảnh):
  - Tập dây sau refine luôn liên thông, có 94–110 đinh lẻ (200 đinh) và 192–206 (400 đinh). Số cầu nối đúng bằng số đinh lẻ / 2 − 1 (46–54 và 95–102), tức khoảng 1–1,5% số dây.
  - Cầu nối chọn theo Δlỗi nên thường **giảm** lỗi (−0,4…−2,5%) vì ngân sách dây của refine đang là giới hạn; ΔSSIM −0,0001…+0,0019. Chỉ astronaut 400 tăng lỗi +0,09% (SSIM không đổi).
  - Thời gian 0,1–0,4 s.
  - Hệ quả cho 5.5: sợi cuối có nhiều hơn `max_lines` khoảng 1–1,5%. Muốn so cùng số dây với greedy thì refine với ngân sách `max_lines − ước lượng số cầu nối` (≈ số đinh lẻ / 2).

Cài đặt task 5.5 (`generator/v2.py`, tích hợp):
- **`solve_linear`** (`algorithm: linear`): ma trận → FISTA → `binarize` → `refine` → `euler_path`.
- **`refine_greedy`** (`refine.after_greedy`, **mặc định bật**): greedy v1 → `trim` về ngân sách → `refine` → `euler_path`.
- **Ngân sách dây:** refine chạy với `max_lines − num_pins/4` (đo ở 5.4: đinh lẻ ≈ N/2, cầu nối ≈ N/4). Nếu sợi cuối vẫn vượt `max_lines` thì `trim` (bỏ dần dây ít hại nhất, Δ chính xác) rồi nối lại, tối đa 8 lần. Đo: 0–5 dây bị bỏ thêm.
- **Hình học:** ma trận dây, refine và euler mô hình dây nối tâm đinh (sườn đinh phụ thuộc thứ tự, mà thứ tự chỉ có sau euler). Canvas cuối (`brightness`, metrics, `error_final`) và `error_greedy` tính bằng hình học tiếp xúc §3.1 (`v2.final_brightness`), nên hai số này so sánh được với nhau; `error_refined` vẫn theo tâm đinh.
- **Kết quả** `V2Result` có các trường exporter cần như `GreedyResult`, thêm `extra_stats` ghi vào `stats` (02 §4). Schema không đổi; `algorithm.version` = `2.0` cho `linear`.
- **Tiến độ:** các pha v2 gọi `progress(done, V2_PROGRESS_TOTAL)`; CLI đổi thanh tiến độ, UI chia thanh: greedy 0–50%, refine 50–100% (v2: 0–100% theo pha).
- **CLI:** `-a/--algorithm greedy|linear`, `--refine/--no-refine`. **UI:** chọn "Greedy (nhanh)", "Greedy + tinh chỉnh", "Tối ưu tuyến tính v2".
- **Quyết định mặc định** (09 §A.4, `benchmarks.md`): greedy + refine. Hai cách có refine ngang nhau, tốt hơn greedy thuần ở mọi ảnh; v2 chậm gấp 1,5–2,2 lần greedy + refine.

## 6. Đánh giá chất lượng (`metrics.py`)

- Render kết quả ở độ phân giải R (mô hình §3, điểm tiếp xúc §3.1), chuyển cả kết quả và target sang **độ sáng sRGB** (cái mắt thấy) rồi **blur Gaussian σ = 1,25 px** (mô phỏng mắt nhìn từ xa).
- `MSE` có trọng số importance (`Σ w·(res − tgt)² / Σ w`), `SSIM` (scikit-image, Gaussian weights) lấy trung bình **trong vòng tròn** (ngoài vòng tròn cả hai đều trắng nên làm SSIM đẹp giả). Lưu vào `stats`.
- `face_ssim`: SSIM trung bình trong các khung mặt (nếu phát hiện được), ghi vào `stats.face_ssim`.
- Tạo ảnh so sánh `compare.png`: gốc | target sau tiền xử lý | kết quả | bản đồ sai số.

## 7. Xuất kết quả (`export.py`)

| File | Nội dung |
|---|---|
| `name.stringart.json` | Đặc tả ở 02 §4 |
| `name.sequence.txt` | v1: mỗi dòng một số đinh (1-based). v2 (nhiều màu): các phần theo thứ tự đan; mỗi phần mở bằng một dòng chú thích `# part j/M: thread k <tên> <#hex>, lines a-b of n, from pin p` rồi các số đinh từ đinh bắt đầu (lặp lại đinh cuối của phần trước cùng màu) tới đinh cuối; đầu file có dòng `#` liệt kê các chỉ. Dòng `#` là chú thích, tool khác bỏ qua được. |
| `name.preview.png` | Render 2048px, chỉ trên nền: mô hình §3 ở độ phân giải S với hình học phóng `s = S/R` và **α·s** (α là độ rộng sợi tính theo px nên tỉ lệ với độ phân giải; hợp lệ khi α·s ≤ 1). Tô màu trong miền tuyến tính `lin = bg·B + thread·(1 − B)` rồi mã hoá sRGB (`darkness.compose_rgb`). Renderer (04) phải dùng đúng công thức này để frame cuối khớp preview. |
| `name.compare.png` | Ảnh so sánh 4 ô (v2: gốc / mục tiêu màu / kết quả + dải màu palette, `export.compare_multicolor_image`) |
| `name.target.png` | Target sau tiền xử lý (mã hoá sRGB), để kiểm tra bằng mắt |
| `name.guide.pdf` | Tờ hướng dẫn in A4 (`guide.py`, §7.1): trang bìa thông số + preview + sơ đồ vòng đinh; bảng 10 bước/hàng, 30 dòng/trang, ô đánh dấu mỗi hàng; v2 chia theo phần màu |

### 7.1 Tờ hướng dẫn PDF (`generator/guide.py`, task 4.2)

- **Đầu vào:** dựng từ `SequenceFile` đã validate, nên dùng được với mọi `*.stringart.json` (v1 và v2): `write_guide_pdf(doc, path, preview)`. CLI `stringart guide x.stringart.json [-o out.pdf] [--preview png]` tự lấy `x.preview.png` cạnh JSON nếu có. `export_all` / `export_multicolor` ghi `name.guide.pdf` mỗi lần generate (`ExportPaths.guide`).
- **Trang bìa:**
  - tên ảnh và thời điểm tạo;
  - thông số: đường kính khung, số đinh và dải số, số bước, chiều dài chỉ, độ dày sợi, màu nền, số trang;
  - màu chỉ; với v2 là danh sách chỉ kèm mẫu màu và số dây mỗi chỉ;
  - preview (thu về JPEG 900 px để file nhẹ);
  - sơ đồ vòng đinh nhìn từ mặt trước: mọi đinh là một chấm, nhãn cách đều khoảng 40 nhãn, đinh đầu tô đỏ, mũi tên chỉ chiều số tăng theo `pin_numbering`;
  - mục "Cách dùng".
- **Trang bảng:** mỗi hàng 10 bước, gồm cột "Bước a–b", 10 số đinh (1-based như TXT) và một ô đánh dấu.
  - Mỗi trang tối đa 30 dòng. Dòng tiêu đề phần chiếm một dòng, không bao giờ nằm cuối trang, và được lặp lại kèm "(tiếp từ trang trước)" khi phần bị ngắt trang.
  - v1 có một phần ("Bắt đầu: buộc chỉ ở đinh p").
  - v2 có mỗi phần trong `order` theo thứ tự đan, tiêu đề ghi chỉ, mẫu màu, dây a–b của chỉ đó và đinh bắt đầu; số bước đếm theo từng chỉ.
- **Font:** TTF hệ thống có dấu tiếng Việt (Arial / Segoe UI / Tahoma / DejaVu Sans). Không có thì dùng Helvetica và bỏ dấu (`guide.ascii_text`).

Chiều dài chỉ = Σ độ dài dây cung (mm) theo `diameter_mm` (dây cung giữa đinh cách nhau k vị trí = `diameter_mm · sin(πk/N)`) + phần quấn đinh (≈ π·d_pin/2 mỗi bước, `d_pin = board.pin_diameter_mm`, mặc định 1,5 mm).

## 8. Kiểm thử thuật toán

- `test_pins`: N đinh cách đều, đinh 1 ở đáy, chiều ngược kim đồng hồ đúng quy ước.
- `test_lines`: tổng coverage của một dây ≈ độ dài dây (sai số < 2%); dây đối xứng.
- `test_greedy`:
  - Ảnh test "một đường chéo đen" thì dây đầu tiên phải trùng đường chéo đó.
  - Ảnh trắng thì dừng sớm, gần như 0 dây.
  - Mọi bước tuân thủ `min_distance`, không lặp cặp.
  - Deterministic với cùng seed.
- Bộ ảnh benchmark: 5 chân dung + 1 thú cưng + 1 logo, lưu MSE/SSIM và thời gian để phát hiện hồi quy.
