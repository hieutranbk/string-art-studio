# 01. Ghi chú nghiên cứu (Research Notes)

> Mục đích: lưu lại các nguồn tham khảo, những gì đã biết về từng nguồn, và câu hỏi cần kiểm chứng khi đọc code. Bổ sung thêm khi tìm được nguồn mới (xem mục "Nguồn cần tìm thêm").
> Trạng thái thông tin: tóm tắt từ README/trang GitHub (12/2026). Chi tiết thuật toán **cần xác nhận lại bằng cách đọc source**.

## 1. Bảng tổng hợp nguồn

| # | Nguồn | Ngôn ngữ | Thuật toán | Điểm đáng học | License | Ưu tiên đọc |
|---|---|---|---|---|---|---|
| 1 | [roy-hachnochi/string-art](https://github.com/roy-hachnochi/string-art) + [bài Medium B&W](https://medium.com/@roy.hachnochi/algorithmic-string-art-b-w-a61fda614f2a) | Python 3.12 | `greedy`, `LS` (least squares), `binary_linear` (khuyên dùng cho B&W), `multicolor_binary_linear` | Mô hình tuyến tính `A·x ≈ b`; tối ưu ở độ phân giải thấp (~900px) rồi render ở kích thước thật; antialias; ảnh trọng số (weights image); xuất MP4 quá trình; giữ đường đi liên tục | **AGPL-3.0**: chỉ học ý tưởng, **không copy code** nếu sản phẩm đóng/thương mại | ⭐⭐⭐ |
| 2 | [kaspar98/StringArt](https://github.com/kaspar98/StringArt) | Python + notebook | Greedy: từ đinh hiện tại thử mọi đinh đích, chọn đường giảm sai số bình phương nhiều nhất | Tham số rõ ràng: khoảng cách đinh, `string strength` 0–1 (mặc định 0.1), lấy mẫu ngẫu nhiên đinh (~50) để tăng tốc, khung tròn/vuông, chế độ chỉ trắng nền đen, chế độ RGB | Không rõ trên trang, cần kiểm tra | ⭐⭐⭐ (baseline dễ đọc) |
| 3 | [prabinpebam/string-art](https://github.com/prabinpebam/string-art) ("String Studio") | JavaScript (web) | Greedy: chọn dây cung có tổng "error" lớn nhất, trừ `line weight` dọc theo pixel; loại các đinh vừa dùng gần đây | Mặc định 300 đinh, 4000 dây, line weight 20 (lượng tông trừ đi mỗi dây, không phải bề rộng nét); sinh theo từng chunk có ngân sách thời gian; cache line samples; xuất SVG + file pin-steps; crop vuông | Không ghi rõ license cho phần chính | ⭐⭐ (tham khảo UX, định dạng export) |
| 4 | [halfmonty/StringArtGenerator](https://github.com/halfmonty/StringArtGenerator) | HTML/JS (+ opencv.js) | Dựa trên công trình của reddit /u/kmmeerts (README không mô tả chi tiết) | Có bản chạy web; là "cây phả hệ" của nhiều generator phổ biến | MIT | ⭐⭐ |
| 5 | [bdring/StringArt](https://github.com/bdring/StringArt) (fork của birsakm/StringArt) | MATLAB (+ Python cho G-code) | Cài đặt của paper Birsak et al. 2018 (xem #6) | Xiaolin Wu antialias, Bresenham, multi-sample correspondence maps; xuất path liên tục, xuất code cho robot | Chưa rõ | ⭐ (đọc paper thay vì code MATLAB) |
| 6 | Paper: Birsak, Rist, Wonka, Musialski, *String Art: Towards Computational Fabrication of String Images*, Eurographics 2018 ([preprint](https://www.cg.tuwien.ac.at/research/publications/2018/Birsak2018-SA/Birsak2018-SA-preprint.pdf)) | n/a | Tối ưu nhị phân, mô hình hoá việc mắt nhìn chỉ ở độ phân giải cao bị "trộn" ở độ phân giải thấp | Ý tưởng **render độ phân giải cao, so sánh ở độ phân giải thấp** (supersampling); ràng buộc một sợi liên tục | n/a | ⭐⭐ |
| 7 | Paper: Demoussel, Larboulette, Dattatreya, *A Greedy Algorithm for Generative String Art*, Bridges 2022 ([link](https://archive.bridgesmathart.org/2022/bridges2022-63.html)) | n/a | Greedy cải tiến | Phân tích các lựa chọn của greedy | n/a | ⭐⭐ |
| 8 | [danielvarga/string-art](https://github.com/danielvarga/string-art) | Python | Sparse least squares trên số nguyên dương, giải bài toán nới lỏng rồi làm tròn | Một hướng LS khác để so sánh | Chưa rõ | ⭐ |
| 9 | Petros Vrellis, *A New Way to Knit* (2016) | n/a | Tác phẩm gốc truyền cảm hứng | Thẩm mỹ, kích thước thực tế | n/a | tham khảo |

## 2. Những điểm chung rút ra

1. **Hầu hết dùng greedy**: tại đinh hiện tại `p`, xét các đinh đích `q`, tính "lợi ích" nếu căng dây `p→q`, chọn `q` tốt nhất, cập nhật ảnh, lặp lại. Kết quả tự nhiên là **một sợi chỉ liên tục**, đúng với cách làm tay.
2. **Ảnh được chuẩn hoá về hình vuông, cắt theo hình tròn**, chuyển grayscale, thường đảo màu (vùng tối = cần nhiều chỉ).
3. **Các mẹo bắt buộc:**
   - Bỏ qua các đinh quá gần đinh hiện tại (`min_distance`) vì dây ngắn sát mép vô ích.
   - Không cho lặp lại cặp đinh vừa đi (lịch sử đinh gần đây) để tránh dao động qua lại.
   - Precompute toạ độ pixel của mọi dây cung (N·(N−1)/2 dây), có trọng số antialias.
   - Tối ưu ở độ phân giải thấp (300–900px), render ở độ phân giải cao.
   - Lấy mẫu ngẫu nhiên một phần đinh đích để tăng tốc (đổi chất lượng lấy tốc độ).
4. **"Line weight" có hai nghĩa** (dễ nhầm, cần định nghĩa rõ trong dự án):
   - (a) Lượng tông màu trừ đi trên ảnh lỗi mỗi khi thêm một dây (prabinpebam: 20 trên thang 255; kaspar98: "strength" 0.1 trên thang 0–1).
   - (b) Độ dày/độ mờ hiển thị của sợi chỉ khi render.
   - Dự án này: **dùng một tham số vật lý** `thread_opacity` (α) chung cho cả thuật toán lẫn renderer, kèm `line_weight` cho UI = α × 255 để quen thuộc với người dùng (xem 03-algorithm-spec.md §3).
5. **Thông số thực tế phổ biến:** 200–400 đinh, 2.000–5.000 đường (B&W), khung 40–70 cm, chỉ ~0,12–0,2 mm.

## 3. Lựa chọn cho dự án

| Hạng mục | Lựa chọn | Lý do |
|---|---|---|
| Thuật toán v1 | Greedy cải tiến (tự viết, numpy + numba) | Ổn định, nhanh, ra một sợi liên tục, dễ debug; tất cả repo đều chứng minh hiệu quả |
| Thuật toán v2 | Binary linear / LS theo ý tưởng Hachnochi (tự cài đặt lại từ bài viết, **không copy code AGPL**) | Chất lượng cao hơn theo tác giả; dùng làm benchmark |
| Cải tiến thêm | Importance map (ưu tiên vùng mặt), preprocessing (CLAHE, gamma), supersampling khi đánh giá | Chân dung đẹp hơn rõ rệt |
| Số đinh | 200 / 240 / 300 / 360 / 400 có cache sẵn | Bao phủ phổ thực tế; 200 khớp video mẫu |
| Định dạng output | JSON (spec riêng) + TXT tương thích (một số mỗi dòng) + PDF tờ hướng dẫn | Dùng cho Simulator, cho người làm thật, và nhập/xuất với tool khác |

## 4. Câu hỏi cần kiểm chứng khi đọc code (checklist)

- [ ] kaspar98: công thức chấm điểm chính xác (sum squared diff trước/sau?), cách xử lý `min distance`.
- [ ] Hachnochi: cách xây ma trận A (antialias, độ phân giải), cách ép nghiệm nhị phân, cách biến tập đường thành **đường đi liên tục** (Eulerian path? greedy chaining?).
- [ ] prabinpebam: chiến lược rút ngắn lịch sử đinh khi N nhỏ; định dạng file pin-steps (để tương thích nhập/xuất).
- [ ] halfmonty / kmmeerts: cách tính độ dày và độ phân giải mặc định.
- [ ] Birsak 2018: công thức supersampling (block size) và cách tính "pin side" (dây đi bên trái hay bên phải đinh).

## 4b. Nghiên cứu bổ sung cho giai đoạn 5 (2026-12-13)

Chi tiết và cách áp dụng: `09-advanced-plan.md`. Các nguồn mới:

| Nguồn | Ý chính |
|---|---|
| [Hachnochi project page](https://roy-hachnochi.github.io/string-art/) | "binary_linear" = greedy trên mô hình tuyến tính (150 đinh ngẫu nhiên mỗi bước); LS rồi lấy ngưỡng thì lệch xa; nhiều màu: greedy chọn cặp (dây, màu), trộn "CMY-log" tuyến tính trong miền log, palette từ histogram + lỗi dithering, thứ tự sáng → tối xen kẽ (bài Medium không truy cập được) |
| Birsak et al. 2018 (đọc toàn văn) | Chỉ đục, 4096² hạ 8×8 xuống 512²; LS làm tròn hỏng (RMS 0,056 → 0,42); greedy thêm rồi bỏ luân phiên tốt hơn GUROBI; một sợi liên tục nhờ cạnh phụ vòng ngoài khung + Hierholzer luân phiên mặt đinh |
| [Demoussel et al., Bridges 2022](https://archive.bridgesmathart.org/2022/bridges2022-63.pdf) | Greedy theo lô (5000 ứng viên ngẫu nhiên, thêm 30 dây mỗi bước), 1000 đinh, 2–9 phút |
| [MöbiuString, arXiv 2611.33918](https://arxiv.org/abs/2611.33918) | Dây = Gaussian 2D khả vi, Adam + bước rời rạc, nhiều màu nhiều lớp; cần GPU (mới đọc tóm tắt) |
| [McDougall, Computational Thread Art](https://www.lesswrong.com/posts/a2v5Syk6gJs7HnRoq/computational-thread-art) | Nhiều màu: dithering → từng màu; chỉ đục; màu tối nằm trên |
| [addisonkopplin/string-art](https://github.com/addisonkopplin/string-art) (MIT) | 1–3 màu chỉ DMC, lỗi trong CIE L*, mỗi lượt màu ≥ 60 dây |

Checklist §4: đã có câu trả lời cho cách Hachnochi ép nghiệm nhị phân (greedy trên mô hình tuyến tính) và giữ đường liên tục (đi tiếp từ đinh cuối), cùng cách Birsak làm một sợi liên tục (cạnh phụ vòng ngoài khung + Hierholzer).

## 5. Nguồn cần tìm thêm (backlog)

- Từ khoá: "string art generator github", "thread art algorithm", "knitting portrait algorithm", "string art color", "string art pin sides".
- Video "making of" trên TikTok/YouTube để tham khảo chuyển động tay và nhịp dựng clip.
- Thư viện asset bàn tay (ảnh PNG có alpha) có license phù hợp, hoặc tự chụp (xem 04 §5).
