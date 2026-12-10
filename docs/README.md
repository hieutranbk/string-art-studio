# StringArt Studio: Bộ tài liệu kế hoạch

Phần mềm nhận một bức ảnh, sinh **thứ tự nối đinh** cho string art tròn, rồi xuất **video mô phỏng quá trình đan** (có tay người, có thể chỉnh tốc độ) giống video mẫu `SampleOfMakingStringArt.mp4`.

## Hai khối chính

| Khối | Đầu vào | Đầu ra |
|---|---|---|
| **A. Generator** (thuật toán) | Ảnh + cấu hình (số đinh, số đường tối đa, độ dày chỉ, …) | `*.stringart.json`: mảng số thứ tự đinh + metadata; ảnh preview PNG; tờ hướng dẫn in PDF |
| **B. Simulator** (mô phỏng và video) | `*.stringart.json` + cấu hình cảnh (scene) + Draw Speed | Video MP4 (9:16 hoặc 16:9), ảnh thumbnail |

Hai khối chỉ giao tiếp qua file JSON nên có thể phát triển, kiểm thử và thay thế độc lập (ví dụ dùng sequence từ một repo khác để đưa vào Simulator).

## Mục lục

| File | Nội dung |
|---|---|
| [01-research-notes.md](01-research-notes.md) | Ghi chú về các repo, bài viết, paper; so sánh và lựa chọn hướng thuật toán |
| [02-architecture.md](02-architecture.md) | Tech stack, cấu trúc thư mục, module, định dạng dữ liệu, file cấu hình |
| [03-algorithm-spec.md](03-algorithm-spec.md) | Đặc tả chi tiết thuật toán (pseudo-code, công thức, tham số) |
| [04-simulation-video-spec.md](04-simulation-video-spec.md) | Đặc tả mô phỏng: dựng cảnh, sợi chỉ, bàn tay, camera, timeline, Draw Speed, render |
| [05-roadmap.md](05-roadmap.md) | Lộ trình theo giai đoạn, task cụ thể, tiêu chí nghiệm thu |
| [06-setup-windows.md](06-setup-windows.md) | Cài môi trường trên Windows + VS Code, lệnh chạy, debug |
| [07-video-reference-analysis.md](07-video-reference-analysis.md) | Phân tích video mẫu: những yếu tố cần tái hiện |

## Quyết định chính (tóm tắt)

1. **Ngôn ngữ:** Python 3.12 cho cả hai khối (numpy + numba để tính nhanh, skia-python để vẽ chống răng cưa, ffmpeg để xuất video). UI ban đầu dùng **Gradio** (chạy trên trình duyệt, không phải viết frontend).
2. **Thuật toán v1:** Greedy có cải tiến (chuẩn ngành, dễ hiểu, cho ra một sợi chỉ liên tục). **v2:** tối ưu "binary linear / least squares" theo hướng của Roy Hachnochi để so sánh chất lượng.
3. **Số đinh:** hỗ trợ N bất kỳ về mặt kỹ thuật nhưng tối ưu, test và cache sẵn cho **200, 240, 300, 360, 400** (200 khớp video mẫu).
4. **Một mô hình tối màu dùng chung:** thuật toán và bộ render dùng **cùng một công thức chồng chỉ** (mỗi sợi phủ thêm opacity α theo kiểu nhân), nhờ vậy preview của thuật toán giống hệt khung hình cuối của video.
5. **Video:** render offline từng frame (không real-time) để đạt chất lượng cao; lớp chỉ được vẽ **tích lũy** (chỉ vẽ thêm các đường mới mỗi frame) nên hàng nghìn đường vẫn nhanh.
6. **Bàn tay:** mô phỏng **tay người thợ đi chỉ qua từng đinh** (kéo căng, vòng đinh, giật căng), không làm tờ hướng dẫn hay tay dò hàng của video mẫu. v1 dùng sprite PNG nhiều tư thế, render từ mô hình 3D tay nữ trẻ (Blender + MPFB2, CC0) bằng script, đổi được nail, vòng tay và nhẫn qua config. Chuyển động theo quỹ đạo easing, có bóng đổ theo độ cao tay và motion blur.

## Cách dùng bộ tài liệu này

- Đọc theo thứ tự 01, 02, 03, 04, sau đó làm theo `05-roadmap.md`, mỗi task có tiêu chí nghiệm thu.
- Nếu dùng AI assistant trong VS Code (Copilot, Claude Code…), có thể đưa từng file spec vào context và yêu cầu implement từng task của roadmap.
