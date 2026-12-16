# 09. Kế hoạch giai đoạn 5: Generator v2, tay 3D (Level 3), nhiều màu chỉ

Lập: 2026-12-13. Ba nâng cấp theo thứ tự ưu tiên của người dùng:
- **A.** Generator v2: tối ưu tuyến tính / LS + đường Euler, benchmark với greedy.
- **B.** Tay 3D render từ Blender, Level 3.
- **C.** Nhiều màu chỉ.

Task chi tiết nằm ở cuối mỗi phần và trong `05-roadmap.md` (giai đoạn 5). Các quyết định người dùng đã chốt ngày 2026-12-13: §E.

Nguồn đã đọc: các link trong từng mục.
- **Giới hạn khi nghiên cứu:** bài Medium của Hachnochi không truy cập được. Ý tưởng của ông lấy từ README repo và trang project https://roy-hachnochi.github.io/string-art/. Repo là **AGPL**: chỉ học ý tưởng, không đọc / chép code.

## 0. Nền tảng chung: mô hình tối màu tuyến tính trong miền log

Mô hình hiện tại `B = Π_j (1 − α·a_ij)^{x_j}` (`generator/darkness.py`) trở thành **tuyến tính chính xác** khi lấy log:

```
−log B_i = Σ_j x_j · w_ij,     w_ij = −log(1 − α·a_ij)
```

- `a_ij`: độ phủ antialias (Xiaolin Wu) của dây j tại pixel i, cùng hàm rasterize với generator v1 (`geometry/lines.py`).
- Đích: `t_i = −log(max(B*_i, ε))` (B* = độ sáng tuyến tính của ảnh đích).
- Trọng số: importance map hiện có.

Đây chính là mô hình của renderer, nên **không vi phạm nguyên tắc một mô hình tối màu**. Mở rộng cho nhiều màu (phần C) chỉ là làm phép này cho từng kênh màu, giống ý tưởng "CMY-log" của Hachnochi.

Kích thước ma trận (ước lượng ~700 phần tử khác 0 mỗi dây ở 600 px):

| Số đinh | Số dây ứng viên | Phần tử ≠ 0 | float32 + int32 |
|---|---|---|---|
| 200 | 19.900 | ~14 M | ~110 MB |
| 400 | 79.800 | ~56 M | ~450 MB |
| 600 (tối đa, `MAX_PINS`) | 153.300 (`min_distance` 45) | ~120 M | ~0,9 GB (đo ở 5.1), dưới giới hạn 2048 MB |

## A. Generator v2: tối ưu tuyến tính + đường Euler

### A.1 Nghiên cứu (tóm tắt)
- **Birsak et al. 2018** ([preprint](https://www.cg.tuwien.ac.at/research/publications/2018/Birsak2018-SA/Birsak2018-SA-preprint.pdf)):
  - **Mô hình:** chỉ đục (opaque), x nhị phân; vẽ ở 4096² rồi hạ 8×8 xuống 512² để so sánh ("mắt trộn chỉ").
  - **Giải LS liên tục rồi làm tròn thì hỏng:** RMS tăng từ 0,056 lên 0,42.
  - **Giải pháp tốt nhất của họ:** greedy thêm dây tới khi lỗi tăng, rồi bỏ dây, rồi luân phiên thêm / bỏ (RMS 0,221 trong 539 s, tốt hơn GUROBI L1 với 0,232 trong 7765 s). Bản đầy đủ mất 2–4 giờ mỗi ảnh.
  - **Một sợi liên tục:** cân bằng bậc vào / ra ở mỗi đinh bằng **cạnh phụ đi vòng ngoài khung** (không tốn ảnh), rồi chạy Hierholzer có ràng buộc luân phiên mặt đinh.
- **Hachnochi** (README):
  - Giải LS rồi lấy ngưỡng: kết quả nhị phân lệch xa nghiệm LS.
  - "binary_linear" thực chất là greedy trên mô hình tuyến tính, mỗi bước chỉ xét 150 đinh ngẫu nhiên.
  - Đường đi liên tục nhờ luôn đi tiếp từ đinh cuối.
- **Demoussel et al., Bridges 2022** ([pdf](https://archive.bridgesmathart.org/2022/bridges2022-63.pdf)):
  - Greedy theo lô: chấm điểm một tập ngẫu nhiên 5000 dây, thêm 30 dây tốt nhất mỗi bước; 1000 đinh, 2–9 phút.
  - Không làm bước bỏ dây vì quá tốn thời gian.
- **MöbiuString** ([arXiv 2611.33918](https://arxiv.org/abs/2611.33918), 2026, mới đọc tóm tắt):
  - Mỗi dây là Gaussian 2D khả vi, tối ưu bằng Adam với cổng mềm và ngân sách số dây, xen các bước rời rạc xoá / tạo / dời dây.
  - Cần GPU (khoảng 10 phút trên RTX 5090). Ngoài phạm vi hiện tại, ghi nhận để tham khảo.
- **Kết luận:**
  - Nghiệm LS thuần không dùng trực tiếp được.
  - Giá trị nằm ở hai chỗ: (1) dùng LS để **chọn tập ứng viên tốt**; (2) bước **tinh chỉnh thêm / bỏ dây** trên mô hình chính xác, áp dụng được cả cho kết quả greedy hiện tại.
  - Không nguồn nào đo định lượng tác động của các dây cầu nối khi ghép thành đường Euler; ta phải tự đo.

### A.2 Thiết kế (`generator/linear.py`, `generator/refine.py`, `generator/euler.py`)
1. **Ứng viên:**
   - Mọi cặp đinh có khoảng cách vòng ≥ `min_distance`.
   - Dựng toàn bộ ma trận CSC float32 bằng numba từ rasterizer hiện có; với giới hạn 600 đinh, ma trận tối đa khoảng 0,9 GB, vừa giới hạn mặc định. Không cần chế độ matrix-free.
   - Tỉa ứng viên (tuỳ chọn, để nhanh hơn ở 400–600 đinh): giải thô ở 300 px rồi giữ top-M dây, hoặc tập ngẫu nhiên kiểu Demoussel (`linear.max_candidates`).
2. **Giải nới lỏng:**
   - Bài toán `min ‖W^{1/2}(A'x − t)‖²`, với `0 ≤ x ≤ 1`.
   - Thuật toán: projected gradient / FISTA viết bằng numba, bước = 1/‖A'‖² (ước lượng bằng power iteration), 50–300 vòng.
   - `scipy` là dependency chính (quyết định §E.4): dùng `scipy.sparse` (CSC / CSR) cho ma trận ứng viên và `scipy.sparse.linalg.lsmr` làm mốc so sánh (nghiệm không ràng buộc, cắt về [0, 1]). Solver chính vẫn là projected gradient / FISTA, vì nó giữ được ràng buộc hộp.
3. **Nhị phân hoá + tinh chỉnh** (`refine.py`, dùng chung cho greedy):
   - Lấy top-K theo x, với K = `max_lines` hoặc tự chọn theo đường cong lỗi.
   - Tìm kiếm cục bộ trên **mô hình nhân chính xác**: thêm dây tốt nhất / bỏ dây tệ nhất / đổi dây, chấp nhận nếu giảm lỗi có trọng số. Luân phiên tới khi không cải thiện hoặc hết ngân sách thời gian.
   - Gain tăng dần được tính bằng numba như `greedy._evaluate`.
4. **Thành một sợi liên tục** (`euler.py`):
   - Các dây đã chọn tạo một đa đồ thị trên N đỉnh.
   - (a) Nối các thành phần liên thông.
   - (b) Ghép các đỉnh bậc lẻ bằng **dây cầu nối** có chi phí = Δlỗi khi thêm dây đó. Dùng ghép tham lam theo chi phí: matching tối ưu cần networkx, là dependency mới, nên không làm. Trên vòng tròn, có thể thử thêm ghép các đỉnh lẻ liền kề theo góc.
   - (c) Chạy Hierholzer.
   - (d) Ghi `stats.bridges`, đo ΔSSIM do cầu nối.
   - **Không làm** cầu nối đi vòng ngoài vành kiểu Birsak (quyết định §E.1). Mọi cầu nối là dây thật trên mặt tranh, nên schema đơn sắc và renderer giữ nguyên.
5. **Tích hợp:**
   - `algorithm: linear` trong `GeneratorConfig` (đã có sẵn literal).
   - CLI / UI chọn thuật toán; `stats` ghi thời gian từng pha, số cầu nối, lỗi trước / sau tinh chỉnh.
   - Không đổi schema khi dùng cầu nối là dây.

### A.3 Task

| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 5.1 | `linear.py`: dựng A' miền log (rasterize bằng numba, lưu `scipy.sparse` CSC float32), tỉa ứng viên, ước lượng bộ nhớ (xong 2026-12-14, 03 §5) | `exp(−A'x)` khớp `render_brightness` của cùng tập dây (sai số < 1e-6); 200 đinh dựng < 10 s, < 200 MB |
| [x] 5.2 | Giải nới lỏng: projected gradient / FISTA (numba), power iteration; `scipy.sparse.linalg.lsmr` làm mốc so sánh | Lỗi giảm đơn điệu; lỗi trong 1% so với LSMR đã cắt về [0, 1]; 200 đinh < 30 s |
| [x] 5.3 | `refine.py`: nhị phân hoá top-K + tìm kiếm cục bộ thêm / bỏ / đổi trên mô hình nhân; dùng được cho output greedy (xong 2026-12-14, 03 §5) | Lỗi có trọng số không tăng; đo SSIM khi áp lên greedy v1 (ghi vào benchmarks) |
| [x] 5.4 | `euler.py`: liên thông + ghép đỉnh lẻ bằng dây cầu nối (chi phí Δlỗi) + Hierholzer (xong 2026-12-14, 03 §5) | Test đồ thị tổng hợp: mọi cạnh đi đúng một lần, số cầu nối ≤ số đỉnh lẻ / 2 + số thành phần; ΔSSIM do cầu nối được đo |
| [x] 5.5 | Tích hợp `algorithm: linear` (config, CLI, UI, export stats) + **benchmark v2 vs greedy** (7 ảnh, 200/400 đinh, cùng số dây: SSIM, SSIM vùng mặt, MSE, thời gian) | Bảng trong `benchmarks.md`; quyết định thuật toán mặc định dựa trên số đo (xong 2026-12-14: mặc định greedy + refine, §A.4) |

### A.4 Kết quả và quyết định (task 5.5, 2026-12-14)
- Benchmark 8 ảnh × 200 / 400 đinh, cùng số dây (`benchmarks.md`, task 5.5):
  - Greedy + refine và v2 (`linear`) cho chất lượng gần như bằng nhau, và đều hơn greedy thuần ở mọi ảnh: SSIM +0,005 / +0,007, SSIM vùng mặt +0,013 / +0,015 (200 / 400 đinh). Nhìn ảnh: mắt, ria, đường viền mặt rõ hơn.
  - Thời gian trung bình: greedy 0,5 / 1,1 s; greedy + refine 5,8 / 9,1 s; v2 8,5 / 20 s (phần lớn ở giải nới lỏng FISTA).
- **Quyết định:** mặc định `algorithm: greedy` + `refine.after_greedy: true` (tinh chỉnh tập dây greedy rồi nối lại một sợi). `algorithm: linear` giữ làm lựa chọn: không hơn greedy + refine mà chậm gấp 1,5–2,2 lần. Muốn greedy thuần (nhanh, chuỗi giống hệt preview trực tiếp): `refine.after_greedy: false` / `--no-refine` / UI "Greedy (nhanh)".
- Hướng còn mở: refine đang chạm `max_rounds` 20 ở hầu hết ảnh; tăng vòng hoặc tối ưu kernel đổi dây có thể thêm chất lượng. LS có lợi hơn khi cần chọn tập dây không phụ thuộc đường đi (ví dụ nhiều màu, phần C).

## B. Tay 3D từ Blender, Level 3

### B.1 Phân tích hiện trạng
- **Hiện trạng:** sprite render một lần bằng camera **trực giao từ trên xuống**, ánh sáng nướng sẵn (mặt trời từ góc trên trái). Khi chạy, sprite xoay 2D theo hướng vai → ngón tay.
- **Hệ quả quan trọng:**
  - Với camera trực giao từ trên xuống, xoay cả cánh tay quanh trục thẳng đứng **đúng bằng** xoay ảnh 2D, nên hình dáng không sai.
  - Cái sai là **ánh sáng nướng sẵn xoay theo tay**: khi tay xoay khoảng 90°, bóng sáng trên tay lệch hẳn so với bóng khung và bóng tay của cảnh.
  - Vì vậy "sprite sheet nhiều góc quay ngang" theo nghĩa đen sẽ tốn ×N dung lượng mà phần lớn chỉ để sửa ánh sáng.
- **Hướng hiệu quả hơn:**
  1. **Relight lúc chạy (deferred shading):** render albedo + normal + AO (+ mask độ bóng) cho mỗi tư thế, rồi tính ánh sáng mỗi frame theo hướng sáng của cảnh đã đổi sang hệ toạ độ sprite. Ánh sáng đúng ở mọi góc, dung lượng gần như không đổi.
  2. **Thêm tư thế thật thay cho thủ thuật 2D:**
     - Các mức với tới (cánh tay duỗi / co, khuỷu tay thật bằng IK), thay cho việc kéo dài cánh tay bằng lặp hàng pixel (`BORDER_REPLICATE`).
     - Chuỗi khung hình ngón tay cho pha quấn đinh (6–8 khung thay vì 2 tư thế `wrap_a` / `wrap_b`) và pha giật căng / kẹp chỉ.
  3. **Sprite theo góc nhìn** (nghiêng camera) chỉ cần nếu sau này thêm bố cục nhìn xiên 3/4. Đây mới là "nhiều góc" thật sự; để tuỳ chọn.
  4. **Chế độ "cinematic"** (thử nghiệm):
     - Xuất quỹ đạo ngón tay của video sang Blender, gắn vào IK của rig MPFB, render EEVEE từng frame rồi ghép lên cảnh 2D (cùng camera trực giao, cùng tỉ lệ px).
     - Đẹp nhất nhưng ước tính 0,3–1 s mỗi frame; hợp cho đoạn intro cận cảnh hoặc video ngắn.

### B.2 Thiết kế
- **Blender** (`scripts/hands/blender_hand.py`):
  - Thêm các pass albedo (màu da / phụ kiện không chiếu sáng), normal trong hệ camera, AO, roughness / specular mask, độ cao (đã có height cho bóng).
  - Giữ pass móng (nails) và phụ kiện như cũ; phụ kiện cũng có normal riêng.
  - `hands.json` v2 có cờ `relightable`; bộ sprite cũ vẫn chạy.
- **Runtime** (`render/hand.py`):
  - Kernel numba: shading Lambert + specular đơn giản + AO.
  - Hướng sáng lấy từ cấu hình cảnh (cùng hướng với `board.shadow_offset_px`), quay ngược theo góc đặt sprite.
  - Nail polish tô trên albedo trước khi relight, nên bóng sáng của sơn vẫn đúng.
  - Mục tiêu: thêm ≤ 2 ms mỗi frame ở 1080p.
- **Thư viện tư thế:**
  - Mỗi tư thế có 3–5 mức với tới (render IK với khoảng cách vai → ngón tay khác nhau).
  - Pha quấn đinh và giật căng có chuỗi khung hình, chọn theo tiến độ pha (`LineGesture.position` đã trả về tiến độ pha q).
  - Chọn mức với tới gần nhất theo khoảng cách thật, crossfade ngắn như hiện tại.
- **Dung lượng:**
  - Hiện 3,4 MB. Ước tính Level 3 (thêm pass × mức với tới × khung ngón tay) khoảng 30–80 MB.
  - **Quyết định §E.2:** chấp nhận 30–80 MB **trong git thường** (không Git LFS). Giữ PNG; nén / atlas chỉ khi vượt 80 MB. Ghi dung lượng thật vào `benchmarks.md` khi xong 5.7 / 5.9.

### B.3 Task

| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 5.7 | Blender: pass albedo / normal / AO / spec / height cho mọi tư thế và phụ kiện; packer + `hands.json` v2 (tương thích ngược) | Bộ sprite mới nạp được; ghép lại albedo × shading với hướng sáng gốc khớp ảnh beauty (sai khác trung bình < 3/255) |
| [x] 5.8 | Relight lúc chạy (numba) theo hướng sáng của cảnh; nail / phụ kiện relight cùng | Test: hướng gradient sáng trên mu bàn tay giữ nguyên (±10°) khi tay xoay −90…+90°; thêm ≤ 2 ms mỗi frame |
| [x] 5.9 | Mở rộng tư thế: các mức với tới bằng IK thật, chuỗi khung hình cho quấn đinh / giật căng; chọn theo tiến độ pha | Không còn kéo dài cánh tay quá X px (chốt X = 40 px); video preset nhìn liền mạch (contact sheet); `test_hand_*` xanh |
| [x] 5.10 | (tuỳ chọn) Sprite theo góc nhìn nghiêng cho bố cục 3/4 | Bố cục nghiêng mới render đúng phối cảnh |
| [x] 5.11 | (thử nghiệm) Chế độ cinematic: xuất quỹ đạo → Blender IK → EEVEE từng frame → ghép | Intro 2 s render được; đo s/frame; so sánh với sprite |

### B.4 Cài đặt task 5.7 (2026-12-14)
- **Blender** (`blender_hand.py`): bật các pass của view layer (diffuse / glossy color + light, emission, environment, normal, AO, position). Render beauty và từng phụ kiện ra EXR multilayer (Blender 5: `media_type = MULTI_LAYER_IMAGE`), lưu PNG từ cùng lần render (`save_render`), rồi đọc EXR bằng OpenImageIO (có sẵn trong Blender) và ghi `<layer>.passes.npz` (float16; Position float32). EEVEE gộp toàn bộ ánh sáng vào kênh "Diffuse/Glossy Direct". Sprite beauty giữ nguyên so với bộ cũ (sai khác ≤ 2/255, phần lớn trùng bit).
- **Packer** (`pack_hand_sprites.py`) ghi thêm cho mỗi tư thế và mỗi lớp phụ kiện, cùng lưới pixel với lớp đó:
  - `.albedo.png`: RGB albedo sRGB, A = độ phủ;
  - `.normal.png`: RGB normal hệ sprite (x phải, y xuống, z về camera), A = độ cao trên điểm thấp nhất của tư thế (`height_scale` px / mức);
  - `.surface.png`: RGB = √(màu glossy), A = AO.
  - Pass đã nhân alpha (premultiplied) được chia lại cho alpha. Position thì không nhân alpha và sai ở pixel viền, nên chỉ lấy trên pixel đục rồi nội suy ra viền.
- **Mô hình shading** (`render/relight.py`, miền linear, hệ số riêng theo kênh RGB):
  - `màu = albedo·(D·[ao, ao·nz, ao·nz², sun, ao·sun]) + spec·(S·[ao, ao·nz, ao·nz², ao·env(nz²), (n·h)^p, ao·(n·h)^p, sun])`, với `sun = max(n·l, 0)`.
  - Các số hạng chỉ phụ thuộc nz (ambient, môi trường studio là ramp theo trục z) không đổi khi sprite xoay quanh trục camera; chỉ `l` đổi (task 5.8).
  - Normal của tay được làm mờ σ = 2 px (`NORMAL_BLUR_PX`): SSS của da làm ánh sáng mềm hơn chi tiết normal, nên sai số giảm từ 3,5 xuống 1,9/255. Phụ kiện không làm mờ.
  - Packer fit D, S bằng bình phương tối thiểu trên chính các map 8 bit đã mã hoá, so với beauty: tay một bộ hệ số, mỗi phụ kiện một bộ. Shininess p chọn trong {8 … 128}.
- **`hands.json` v2:**
  - `version: 2`, `relightable: true`;
  - `shading` gồm `light_dir` (hướng tới nguồn sáng, hệ sprite), `hand`, `accessories`, `fit_error`;
  - mỗi tư thế có `relight` và `height_range_px`; lớp phụ kiện có `relight`.
  - Loader đọc cả v1 (không map). Tay trái lật map và đổi dấu normal x; `light_dir` của bộ trái lật x.
- **Kết quả:**
  - Tay: relit với hướng sáng gốc lệch so với beauty trung bình 1,76–1,99/255 (6 tư thế). Phụ kiện vải / ngọc khớp tốt: `red_string` 1,5, `pearl_beads` 3,1.
  - Kim loại khớp kém: `gold_bangle` 8,8, `ring` 10,2, `silver_chain` 27,8. Nguyên nhân là highlight rất gắt (glossy light tới 11–19) trên ít pixel; dây bạc chỉ có khoảng 800 px đục.
  - **Đề xuất cho 5.8:** relight phụ kiện kim loại (và có thể cả tay) theo hiệu, `beauty + shade(l) − shade(l₀)`. Ở hướng sáng gốc cách này trả đúng ảnh beauty, chỉ phần thay đổi do ánh sáng là theo mô hình.

### B.5 Cài đặt task 5.8 (2026-12-14)
- **Relight theo hiệu** (`render/relight.py`): chỉ tính lại phần phụ thuộc hướng sáng, cộng vào sprite đã tô nail và ghép phụ kiện.
  - Công thức: `màu(l) = rest + k_sun·max(n·l, 0) + k_half·max(n·h, 0)^p`, với `rest = màu gốc − k_sun·sun(l₀) − k_half·half(l₀)^p`.
  - `k_sun = albedo·(D₃ + D₄·ao) + spec·S₆`, `k_half = spec·(S₄ + S₅·ao)`.
  - Ở hướng sáng gốc, kết quả trùng sprite cũ. Phần dư của mô hình (kim loại) không làm sai ảnh.
- **Nail:** sơn được tô lên albedo trước (`paint_nail_albedo`, dùng chung `_polish` với `apply_nails`), nên lớp sơn nhận ánh sáng mới.
- **Phụ kiện:** dùng hệ số riêng, trộn theo alpha. Ở pixel phụ kiện phủ ≥ 50%, normal và shininess lấy theo phụ kiện.
- **Hướng sáng của cảnh:** ngược hướng `hands.shadow.offset` (cùng hướng với bóng tay), độ cao lấy theo ánh sáng lúc render sprite.
  - Mỗi lần vẽ, hướng sáng được quay ngược theo góc của `placement.matrix` (sprite → thế giới) để đưa về hệ sprite.
  - Bộ tay trái dùng `light_dir` đã lật.
- **`HandRig`:**
  - `PreparedSprite.relight` (`PackedRelight`) chỉ giữ các pixel có alpha > 0. Hệ số dựng ở độ phân giải gốc rồi thu nhỏ (có trọng số alpha); phần `rest` tính trên sprite đã thu nhỏ.
  - Dữ liệu đóng gói được cache trên `HandSpriteSet` theo (bên tay, tư thế, kiểu, kích thước).
  - Ảnh đã relight được cache LRU 64 theo góc phương vị lượng tử 1°.
  - Kernel numba chạy trên các pixel đó, đổi linear → sRGB bằng LUT 16384 mức.
- **Config:** `hands.relight: true` (mặc định). Đặt `false`, hoặc dùng bộ sprite v1, hoặc `shadow.offset = (0, 0)` thì giữ ánh sáng nướng sẵn như trước.
- **Đo nghiệm thu:** hồi quy độ sáng (linear) của mu bàn tay theo normal ở hệ khung hình, `lum ~ 1 + nx + ny + nz + nz²`; hướng `(c_nx, c_ny)` là hướng gradient sáng. Phải có nz: mặt mu tay nghiêng về một phía nên nz tương quan với nx, ny.

### B.6 Cài đặt task 5.9 (2026-12-14)
- **Quyết định (người dùng):**
  - Tách sprite thành hai lớp: lớp **cánh tay** theo mức với tới và lớp **bàn tay** theo tư thế / khung, ghép lúc chạy. Không render đủ mọi tổ hợp tư thế × mức.
  - Ngưỡng X = 40 px.
  - Dời điểm vai của 2 preset để vai nằm trong tầm với.
- **Blender:**
  - 5 mức `arm_0`…`arm_4`, khuỷu gập 105 / 80 / 58 / 36 / 14°. Khuỷu chĩa ra ngoài, bắp tay giữ độ dốc của `UPPER_ARM_DIR`.
  - Render cả bắp tay (thêm nhóm `upperarm01`). Camera xoay để bắp tay đi ra ở mép dưới; 1800 px/đơn vị.
  - Roll của `lowerarm01` khoá theo tư thế tham chiếu. Không khoá thì tiết diện cẳng tay lệch, lộ viền lớp bàn tay ở mức gập mạnh.
  - Khung `wrap_1`…`wrap_4`, `tug_1`, `tug_2` nội suy từ các tư thế gốc (`TWEENS`); ngón cái IK nội suy giữa hai đích.
  - Render thêm: 6 khung × 12 s + 5 mức × 4 s, khoảng 1 phút.
- **Packer:**
  - Lớp bàn tay mờ dần dọc cẳng tay (0,35 → 0,5); lớp cánh tay bắt đầu ở 0,30.
  - Normal của cánh tay đổi sang hệ sprite theo trục camera (`cam_x`, `cam_y`). Mỗi mức có `light_dir` riêng; dùng hệ số shading của tay (không fit thêm).
  - Relight khớp beauty 1,7–2,3/255.
  - `hands.json` v3 có `arms` và `sequences`.
- **Runtime** (`render/hand.py`):
  - `HandRig` chọn mức với tới, xoay theo khớp vai của mức đó, đẩy vai lùi khi đầu ngón tới quá gần (§04 5.3).
  - `draw` ghép lớp bàn tay (biên trong suốt) lên lớp cánh tay (`BORDER_REPLICATE`) bằng kernel numba `_under_into`; trùng lớp cánh tay thì gộp lại.
  - Relight cả hai lớp; cache ảnh đã relight 64 → 128.
  - `HandMotion` chọn khung theo tiến độ pha.
- **Giới hạn:**
  - Ở mức gập mạnh nhất có một gai lưới nhỏ ở đỉnh khuỷu (do khoá roll), vài pixel ở cỡ khung.
  - Đổi mức với tới là crossfade 0,1 s giữa hai khuỷu khác nhau, không nội suy liên tục.
  - Preset người dùng có điểm vai quá xa vẫn thấy phần kéo dài. Điều kiện: vai ngoài khung và cách đinh xa nhất ≤ tầm với.

### B.7 Cài đặt task 5.10 (2026-12-15)
- **Quyết định (người dùng):** làm đầy đủ: camera nghiêng trong config + preset 3/4 mới; một góc nghiêng 35°, sprite tay theo 12 góc phương vị (mỗi 30°).
- **Cảnh phẳng:** `view: {tilt_deg, fov_deg}` (04 §6.1). Mọi thứ trên mặt bàn (gỗ, khung, đinh, dây, bóng) đều phẳng, nên vẫn dựng top-down trên một *canvas mặt phẳng* rộng hơn khung hình rồi nắn bằng **một homography** H (mặt bàn → màn hình) của camera pinhole. Camera ảo chỉ còn là phép 2D sau H (một `warpPerspective` mỗi frame).
- **Blender** (`blender_hand.py --tilt 35`): camera trực giao nghiêng 35°, quay quanh trục đứng 12 bước, **mặt trời quay theo camera** (ánh sáng cố định so với camera). Mỗi góc render đủ 12 tư thế / khung (beauty, nails, đầu móng, 5 phụ kiện) và 5 mức cánh tay ở 2400 / 1200 px/đơn vị; không render pass relight. Ghi thêm toạ độ thế giới của các điểm neo và phép chiếu thế giới → pixel. 1212 ảnh, 5,4 phút.
- **Packer** (`--tilt`): bàn tay mờ dọc cẳng tay như 5.9. Cánh tay được **xoay để bắp tay đi ra ở mép dưới**, cắt ở 0,4 bắp tay trước vai (từ góc nhìn nghiêng thấy được lỗ hở của lưới ở vai), nên runtime kéo dài được như top-down. Mỗi tư thế / cánh tay có:
  - `ground`: affine pixel sprite top-down → pixel sprite nghiêng trên mặt bàn (mặt phẳng z0 qua đầu ngón thấp nhất). Khớp toạ độ thế giới với anchor của bộ top-down: sai số 0,005 px.
  - `lift`: độ cao các điểm neo trên mặt bàn (px top-down).
- **Runtime** (`render/hand_tilt.py`):
  - Đặt tay **y như top-down** (`HandRig.place` trên canvas mặt phẳng: góc, mức với tới, vai lùi). Một lớp vẽ bằng ma trận M thì bản nghiêng vẽ bằng camera ∘ M ∘ ground⁻¹: chính xác trên mặt bàn, nên đầu ngón nằm đúng trên đinh.
  - **Phần nhô cao** (cổ tay ~8 cm, vai ~15 cm trên mặt bàn) qua homography mặt bàn sẽ lệch, mà lệch khác nhau giữa hai góc phương vị (thành hai cánh tay). Mỗi góc có thêm một affine hiệu chỉnh trong màn hình, **chung cho lớp bàn tay và lớp cánh tay** (hai lớp khớp nhau trên mặt bàn nên vẫn dính nhau), đưa các điểm neo (đầu ngón, khe ngón, cổ tay, khuỷu, vai) về hình chiếu phối cảnh thật theo `lift`; đầu ngón giữ chính xác (độ cao tính tương đối với nó).
  - Chọn **góc phương vị gần nhất** với hướng camera nhìn tay, có trễ 2°, đổi góc thì chuyển mờ 0,15 s. Trộn liên tục hai góc kề nhau (cách 30°) cho ra hai bộ ngón tay nên bỏ.
  - Không relight: ánh sáng nướng sẵn theo camera, luôn đúng hướng trên màn hình. Bóng tay: như top-down, offset qua affine cục bộ của H tại đầu ngón.
  - Tay trái: soi gương bộ tay phải (ảnh, anchor và `ground`).
- **Kết quả** (`benchmarks.md` §Task 5.10): đầu ngón trên đinh 0,00 px; hai lớp khớp ≤ 0,5 px; điểm neo cao lệch hình chiếu thật trung vị 15 px (bàn tay) / 9 px (cánh tay) với fov 20°. Phần lệch chủ yếu do lệch góc phương vị (≤ 15°) và vì sprite chỉ render ở một góc nghiêng (góc nghiêng thật trong khung 25–45°). Vẽ tay 2,7 ms/frame (top-down 2,1 ms); asset +22 MB.
- **Giới hạn:** cảnh nghiêng dùng bộ nghiêng gần nhất trong ±10°, ngoài khoảng đó báo lỗi (cần render thêm); không relight theo hướng sáng tuỳ chỉnh; nhìn từ phía người thợ nên vai phải nằm ngoài đáy khung (preset đặt sẵn).

### B.8 Cài đặt task 5.11 (2026-12-15, thử nghiệm)
- **Luồng 3 bước** (04 §5.9):
  1. `stringart cinematic-track` phát lại đúng animation tay của lần render (cùng `build_render`, cùng chuỗi lời gọi `HandAnimator.samples`) và ghi `track.json`.
  2. `blender_cinematic.py` render từng frame bằng rig MPFB của `blender_hand.py`.
  3. `stringart render --hand-frames` ghép frame Blender thay cho sprite của tay chính.
- **"IK" ở đây là gì:** cẳng tay và bàn tay của rig không đổi theo độ gập khuỷu (cùng cẳng tay chung với sprite), nên khuỷu chỉ còn một bậc tự do.
  - Một lần đặt tư thế cho ra vector khuỷu → đầu ngón. Tìm độ gập khuỷu (0–150°) sao cho vai cách đầu ngón đúng khoảng cách tới điểm neo vai (tìm lưới rồi golden-section), rồi đặt tư thế lần hai.
  - Ngón cái vẫn dùng IK constraint như sprite.
  - Thay cho 5 mức cánh tay rời rạc trộn mờ: khuỷu gập liên tục, sai số khoảng với 0 px.
- **Tư thế:** trộn 3D thật giữa tư thế đang tắt và tư thế mới (nội suy góc khớp và đích ngón cái), thay cho trộn mờ hai sprite.
- **Camera:**
  - Trực giao từ trên xuống, xoay theo hướng đầu ngón → vai của track.
  - Tỉ lệ = `px_per_unit` của sprite (3600 × `base_scale` × scale đặt tay) × zoom camera của frame: 1 px render = 1 px output, nên intro zoom 2,5× vẫn nét.
  - Chỉ render phần cánh tay nằm trong khung nhìn (cộng lề bóng): 0,3–1 Mpx mỗi frame.
- **Ánh sáng:** mặt trời theo hướng sáng cảnh (cùng hướng relight của sprite, ngược offset bóng), xoay cùng camera.
- **Mỗi frame 3 lượt render:** beauty (móng tự nhiên + vòng / nhẫn của cảnh), nails (sơn trắng), nailtip. Python sơn móng bằng đúng hàm của sprite (`apply_nails`, `pack_nails` dùng chung với packer). Bóng tay và độ mờ như sprite; chỉ, vòng chỉ, tay đỡ vẫn theo animation 2D.
- **Kết quả** (`benchmarks.md` §Task 5.11): intro 2 s (60 frame, 1920 × 1080) render trong 100 s.
  - 1,8 s cho mỗi frame có tay (trung vị), beauty 32 mẫu chiếm phần lớn; cộng ~12 s nạp model MPFB mỗi lần chạy.
  - Ghép vào video: 24 fps (sprite: 30 fps).
  - So với sprite: cùng vị trí và hình dáng (đầu ngón trên đinh).
  - Khác biệt nhìn thấy: khuỷu gập liên tục, ánh sáng đúng hướng không cần relight, nếp khuỷu rõ hơn.
- **Giới hạn:**
  - Không motion blur (sprite trung bình tới 5 mẫu trong một frame).
  - Chỉ tay chính; tay đỡ vẫn là sprite.
  - Chỉ cảnh nhìn từ trên xuống.
  - Tay vươn quá tầm thì cánh tay thẳng và đầu vai có thể lộ trong khung (sprite kéo dài bằng lặp hàng pixel).
  - Track và `render` phải cùng cảnh và tuỳ chọn, sai thì báo lỗi.
  - Mỗi frame tạo lại vật liệu phụ kiện: đoạn dài (hàng nghìn frame) nên chia nhiều lần chạy (Blender bỏ qua frame đã có).

## C. Nhiều màu chỉ

### C.1 Nghiên cứu (tóm tắt)
- **Hachnochi** ([project page](https://roy-hachnochi.github.io/string-art/), [README](https://github.com/roy-hachnochi/string-art)):
  - Hai cách: (a) dithering Floyd–Steinberg ra palette nhỏ, mỗi màu giải đơn sắc riêng rồi trộn; (b) **greedy chung chọn cặp (dây, màu)** trên mô hình tuyến tính.
  - **Mô hình trộn "CMY-log":** `p = 1 − Π(1 − C_j)^{x_j}`, tuyến tính trong miền log.
  - **Palette:** luôn có đen và trắng; chọn từ một từ điển khoảng 25 màu theo histogram rồi thử lỗi dithering trên các mảng nhỏ. K-means bị khuyên không dùng vì cho ra màu trung bình, không phải màu thật sự hay gặp trong ảnh.
  - **Thứ tự đan:** sáng → tối, đảo danh sách mỗi màu để dây quan trọng nằm trên, xen kẽ theo từng phần.
  - Mỗi màu một đường đi liên tục.
  - Khoảng 10.000 dây cho ảnh màu.
  - Nền trắng.
  - **Hạn chế (tác giả tự nêu):** rất nhạy với palette; mô hình bỏ qua việc chỉ thật che nhau.
- **McDougall, Computational Thread Art** ([LessWrong](https://www.lesswrong.com/posts/a2v5Syk6gJs7HnRoq/computational-thread-art)): coi chỉ là đục; màu tối nằm trên; xen kẽ mỗi màu khoảng ⅓.
- **addisonkopplin/string-art** (MIT): 1–3 màu chỉ DMC, lỗi tính trong CIE L*; mỗi lượt một màu ≥ 60 dây để giảm số lần đổi chỉ.
- **kaspar98**: mô hình cộng RGB, nên tác giả không xuất thứ tự đan vì không làm thật được. Đây là bài học: mô hình phải làm được ngoài đời.
- **Đánh giá:** chưa nguồn nào đo định lượng. Đề xuất ΔE00 trung bình trên ảnh Lab đã blur (kiểu S-CIELAB đơn giản) + SSIM trên L*.

### C.2 Thiết kế
- **Mô hình màu** (mở rộng `darkness.py`, đơn sắc là trường hợp riêng, kết quả trùng từng bit):
  ```
  R_ch = bg_ch · Π_j (1 − α·a_ij·(1 − c_j,ch))^{x_j}      (linear RGB, ch ∈ {R, G, B})
  ```
  - Chỉ màu `c` lọc bớt ánh sáng như một lớp kính màu; không phụ thuộc thứ tự. Tuyến tính trong miền log theo từng kênh, nên dùng lại được hạ tầng của phần A.
  - **Quyết định §E.3: chỉ hỗ trợ nền sáng** với mô hình lọc màu này. Mô hình không làm sáng được nền (chỉ trắng trên nền tối không biểu diễn được), và người dùng bảo đảm input không dùng nền tối. Không làm mô hình che phủ ("over"). Config nhiều màu nên kiểm tra và từ chối màu mặt khung quá tối (ví dụ độ sáng tương đối < 0,5), báo lỗi rõ ràng.
- **Nền (cùng chiến lược với đơn sắc, quyết định của người dùng 2026-12-15):** input PNG luôn đã tách nền; nền chấp nhận lệch màu, lệch độ đậm nhạt giữa các vùng, chi tiết nhân vật mới quan trọng. Vì vậy module nhiều màu dùng **chung bản đồ importance** của `preprocess` (nền đã tách: `light` 0 / `dark` 0,3; nền sáng không alpha: `background_weight` 0,1; trọng số tông; mặt), chỉ khác mục tiêu là màu (`Target.color`, `filter_target`, 03 §3.2). Palette tự động (5.13) và metrics màu (ΔE00, SSIM L*, 5.14) tính trên vùng nhân vật (importance / alpha), không để màu nền kéo palette hay số đo.
- **Palette** (`generator/palette.py`):
  - Thủ công: người dùng chọn K màu chỉ từ danh sách có tên (kiểu DMC rút gọn).
  - Tự động: từ điển khoảng 25 màu, lấy top màu theo histogram ảnh đã blur, chọn tổ hợp K màu (gồm đen) có lỗi dithering nhỏ nhất trên các mảng ngẫu nhiên.
  - K mặc định 3–4.
- **Solver** (`generator/multicolor.py`):
  - Greedy chung chọn (dây, màu) theo gain trên residual log từng kênh, có importance map.
  - **Mỗi màu một sợi liên tục:** mỗi màu giữ đinh hiện tại riêng, mỗi bước xét K × ứng viên từ các đinh hiện tại.
  - Tuỳ chọn tinh chỉnh bằng `refine.py` (A.2) trên mô hình màu.
- **Thứ tự đan** (chỉ ảnh hưởng video và cách làm thật, không ảnh hưởng ảnh cuối vì mô hình không phụ thuộc thứ tự):
  - Chia mỗi màu thành các phần (≥ 60 dây, khoảng 3–4 phần), xen kẽ sáng → tối.
  - Mỗi phần là một đoạn liên tục của đường đi màu đó.
- **Schema** `*.stringart.json` v2:
  - `threads: [{color, name, sequence}]` + `order: [{thread, start, end}]`.
  - Đọc được v1 (một màu).
  - TXT xuất thứ tự theo từng phần, ghi rõ đổi màu ở đâu.
- **Renderer:**
  - Lớp chỉ 3 kênh dùng cùng mô hình.
  - Mỗi lần đổi phần màu: tay buộc chốt chỉ cũ, thắt nút chỉ mới ở đinh bắt đầu (dùng lại vũ đạo intro / outro của 3.7).
  - Chỉ tự do và cuộn chỉ theo màu hiện tại.
  - Overlay hiện màu đang đan.
- **Đánh giá:** `metrics.py` thêm ΔE00 trên ảnh Lab đã blur (`skimage.color.deltaE_ciede2000`, đã có) + SSIM trên L*.
- **UI (task 5.17):** khối "Chỉ màu" ở bước 2: một màu / palette tự động (số màu 2–6, gồm đen) / tự chọn màu chỉ (đen luôn có); nút xem trước palette (mục tiêu màu | dithering + dải màu, palette được giữ lại cho lần sinh nếu widget không đổi); chọn preset `color_*` tự chuyển sang palette tự động. Sinh nhiều màu báo tiến độ theo số dây rồi hiện preview màu, ΔE00, số phần màu; bước 3 render file v2 như thường, ước tính thời lượng có tính quãng đổi chỉ.

### C.3 Task

| Task | Mô tả | Nghiệm thu |
|---|---|---|
| [x] 5.12 | `darkness.py` nhiều kênh (mô hình lọc màu); đơn sắc là trường hợp riêng (xong 2026-12-15, 03 §3.2) | Ảnh đơn sắc trùng từng bit với v1; test màu: một dây đỏ trên nền trắng cho đúng giá trị kênh |
| [x] 5.13 | `palette.py`: palette thủ công + tự động (histogram + lỗi dithering, chỉ trên vùng nhân vật theo importance / alpha), xem trước dithering | Ảnh tổng hợp 3 màu chọn lại đúng 3 màu; palette có đen; màu nền đã tách không vào palette |
| [x] 5.14 | `multicolor.py`: greedy chung (dây, màu) trên `filter_target` với importance chung (nền thấp), mỗi màu một đường liên tục; metrics ΔE00 + SSIM L* có trọng số / trên vùng nhân vật | Ảnh tổng hợp nhiều màu: ΔE00 giảm đơn điệu theo số dây; 3 ảnh chân dung màu với số đo trong benchmarks |
| [x] 5.15 | Schema `*.stringart.json` **v2** (threads + order; quyết định §E.5), export TXT theo phần màu, vẫn đọc v1 (xong 2026-12-15, 02 §4.1, 03 §3.5) | Validate schema; JSON v1 cũ render như cũ |
| [x] 5.16 | Renderer màu: canvas 3 kênh, thứ tự phần màu, tay đổi chỉ (buộc / thắt nút), cuộn chỉ theo màu (xong 2026-12-15, 04 §3.3) | Frame cuối khớp preview màu (MSE < 1e-3); video có cảnh đổi chỉ |
| [x] 5.17 | UI + preset màu + benchmark tổng (xong 2026-12-15, preset `color_400`, `benchmarks.md`) | Người dùng chọn palette, sinh và render màu trọn quy trình trong UI |

## D. Thứ tự đề xuất và ước lượng

| Khối | Task | Ước lượng | Phụ thuộc |
|---|---|---|---|
| A. Generator v2 | 5.1–5.5 | 5–7 ngày | Không |
| B. Tay Level 3 | 5.7–5.9 (+5.10, 5.11) | 6–10 ngày (render Blender tốn thời gian máy) | Không (song song được với A) |
| C. Nhiều màu | 5.12–5.17 | 7–10 ngày | Dùng lại miền log và `refine.py` của A |

- Làm theo thứ tự ưu tiên A → B → C.
- C đặt sau A vì dùng chung hạ tầng ma trận miền log và bước tinh chỉnh.
- B độc lập, có thể chen giữa khi chờ benchmark dài của A.

## E. Quyết định đã chốt (người dùng, 2026-12-13)

1. **Cầu nối đường Euler (A):** chỉ dùng dây cầu nối thật trên mặt tranh. **Bỏ** tuỳ chọn đi vòng ngoài vành (task 5.6 cũ đã xoá; schema đơn sắc không đổi).
2. **Dung lượng sprite Level 3 (B):** chấp nhận 30–80 MB **trong git thường**, không dùng Git LFS.
3. **Nền cho nhiều màu (C):** **chỉ nền sáng** với mô hình lọc màu; người dùng bảo đảm input không dùng nền tối. Không làm mô hình che phủ phụ thuộc thứ tự.
4. **Dependency:** `scipy>=1.12` là **dependency chính** (đã chuyển từ nhóm `extra` sang `dependencies` trong `pyproject.toml`). Dùng cho `scipy.sparse` và LSMR so sánh ở 5A; dùng được ở các phần khác khi hợp lý.
5. **Schema:** đồng ý tăng `*.stringart.json` lên **v2** cho nhiều màu (threads + order). Reader vẫn đọc v1; file đơn sắc có thể tiếp tục ghi v1.

## F. Pin sides: 2N móc, hình học quấn chỉ chính xác (kế hoạch, chưa xếp lịch, 2026-12-16)

### F.1 Nghiên cứu (tóm tắt)
- **Birsak et al. 2018** ([preprint](https://www.cg.tuwien.ac.at/research/publications/2018/Birsak2018-SA/Birsak2018-SA-preprint.pdf)):
  - §3: vì đinh có bề rộng, mỗi cặp đinh nối được theo **4 cách** (2 tiếp tuyến ngoài, 2 tiếp tuyến chéo). Nếu chỉ dùng một kiểu nối thì sai số lớn và sinh vân moiré. Biến tối ưu là một mảng nhị phân trên không gian cạnh mở rộng gồm cả 4 kiểu nối.
  - §6.2: tại mỗi đinh, các kiểu nối chia thành nhóm vào (1-3) và nhóm ra (2-4). Điều kiện đan được bằng một sợi là tại mỗi đinh, số cạnh nhóm 1-3 bằng số cạnh nhóm 2-4; nếu đường đi không khép kín thì đinh đầu và đinh cuối được lệch 1. Điều kiện này chặt hơn "chẵn bậc".
  - §6.3: cân bằng nhóm bằng cạnh phụ đi vòng ngoài khung. Dự án không dùng cách này (§E.1), thay bằng dây cầu nối thật chọn trong 4 kiểu nối.
  - §6.4: Hierholzer được sửa để vào đinh bằng nhóm nào thì phải ra bằng nhóm kia.
- **Demoussel et al. 2022** ([Bridges](https://archive.bridgesmathart.org/2022/bridges2022-63.html)): chỉ ghi nhận điểm đến và điểm rời đinh khác nhau, rồi dẫn lại Birsak.

### F.2 So với hiện tại
- `pin_contact: tangent` dùng quy tắc "ngoài lòng chữ V" (`geometry/lines.tangent_endpoints`), tức chiều quấn ngắn nhất tại mỗi đinh.
- Greedy biết sườn rời đinh, nhưng sườn đến chỉ được sửa sau khi đã chọn đinh kế tiếp.
- Tay trong video (`render/hand.py`, wrap sweep) chọn chiều quét tránh lòng chữ V.

### F.3 Mô hình đề xuất
- **Nút:** mỗi nút là một cặp (đinh, σ), với chiều quấn σ ∈ {↻, ↺}, tổng cộng 2N nút.
- **Dây:** dây (b, σ) → (c, τ) là một tiếp tuyến duy nhất. Nếu σ = τ thì đó là tiếp tuyến ngoài (như dây curoa thẳng); nếu σ ≠ τ thì là tiếp tuyến chéo (như dây curoa bắt chéo). Vì vậy mọi dây được xác định chính xác ngay lúc chọn.
- **Dây vật lý và điều kiện cân bằng:** mỗi dây vật lý là một cạnh vô hướng giữa hai nửa đinh. Đường đi phải vào một nửa và ra nửa kia, tương đương điều kiện cân bằng nhóm §F.1.
- **Ba chế độ** (config `generator.wrap`):

| Chế độ | Ứng viên mỗi bước | Ghi chú |
|---|---|---|
| `minimal` | N | Như hiện tại, giữ làm mặc định để so sánh |
| `fixed` | N | Luôn quấn một chiều (↻ hoặc ↺), đúng vật lý tuyệt đối, không tốn thêm thời gian, hướng dẫn đơn giản |
| `free` | 2N | Đầy đủ như Birsak |

### F.4 Cải thiện kỳ vọng và chi phí
- **Chắc chắn:**
  - gain của greedy đúng tuyệt đối;
  - TXT / PDF ghi chiều quấn ↻/↺ ở từng đinh;
  - tay trong video quấn đúng chiều;
  - chiều dài chỉ tính cả cung quấn quanh đinh.
- **Phụ thuộc độ phân giải:**
  - Các tiếp tuyến của một cặp đinh lệch nhau tới 2r ở mỗi đầu. Ngoài thực tế, đinh 1,5 mm cho khoảng 10 lần bề rộng sợi; ở R = 600 thì r chỉ khoảng 0,9 px.
  - Nhiều vị trí dây hơn có thể giảm thêm vân tròn và nút ở tâm, nhưng ở R = 600 dự đoán chỉ được +0,000 đến 0,01 SSIM. Phải đo trước.
- **Chi phí:**
  - greedy `free` tốn gấp khoảng 2 lần;
  - ma trận `linear` tăng 4 lần số cột (cần tỉa và kiểm tra `estimate_bytes`);
  - phải viết lại Euler;
  - schema thêm mảng `wraps` tuỳ chọn;
  - canvas và tay phải nhận chiều quấn.

### F.5 Task (5D, chưa xếp lịch)

| Task | Mô tả | Nghiệm thu |
|---|---|---|
| 5.18 | Đo trước: render lại lời giải hiện có với chiều quấn `minimal` / `fixed` / tối ưu cục bộ ở 600 / 1200 / 2048 px; greedy R = 1200 so với 600; đo vân ở tâm | Số liệu trong benchmarks. **Chỉ làm `free` nếu được ≥ +0,005 SSIM hoặc vân giảm rõ** |
| 5.19 | Hình học: 4 tiếp tuyến (b, σ) → (c, τ), `wrap_endpoints(points, wraps, r)`; `render_brightness` / `render_transmission` nhận `wraps` | Chiều quấn suy ra từ hướng rẽ cho kết quả trùng từng bit với `tangent_endpoints`; độ dài đúng hình học |
| 5.20 | Greedy đơn sắc và nhiều màu trên trạng thái (đinh, σ): `fixed` N ứng viên có hướng, `free` 2N ứng viên; bỏ bước sửa điểm đến; `used_pairs` theo (cặp đinh, kiểu nối) | Tổng gain bằng độ giảm lỗi ở chế độ tiếp tuyến |
| 5.21 | `linear` / `refine` theo (cặp đinh, kiểu nối) có tỉa; Euler trên nửa đinh: Hierholzer ghép nhóm A với nhóm B, nối chu trình bằng cách đổi cặp ghép, cầu nối là dây tiếp tuyến thật chọn trong 4 kiểu để cân bằng nhóm | Đường đi thoả điều kiện nhóm; số cầu nối ghi vào benchmarks |
| 5.22 | Schema: mảng `wraps` tuỳ chọn (v1 song song với `sequence`, v2 theo từng chỉ; file không có `wraps` hiểu là `minimal`); TXT ghi ↻/↺; canvas và tay quấn theo σ | File cũ render như trước; frame cuối khớp preview |
| 5.23 | UI tuỳ chọn "Kiểu quấn đinh" + benchmark 3 chế độ × 200 / 400 đinh, đơn sắc và nhiều màu | Bảng benchmark tổng |

Ước lượng: 5.18 khoảng 1 ngày. Nếu làm đủ 5.19–5.23 thì thêm 5–7 ngày; nếu chỉ làm `fixed` thì thêm khoảng 3 ngày.

Câu hỏi mở (hỏi người dùng khi xếp lịch):
1. Chế độ `fixed` mặc định ↻ hay cho chọn?
2. Có tăng độ phân giải tính lên khoảng 1200 px không (thời gian tăng khoảng 4 lần)?
