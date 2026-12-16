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
| [10-user-guide.md](10-user-guide.md) | **Hướng dẫn người dùng**: cài đặt (`run.bat`), dùng giao diện từng bước, quấn tranh theo PDF, dòng lệnh, xử lý sự cố |
| [09-advanced-plan.md](09-advanced-plan.md) | Kế hoạch giai đoạn 5: Generator v2 (LS + Euler), tay 3D Level 3 (relight, thêm tư thế), nhiều màu chỉ |
| [08-handoff.md](08-handoff.md) | **Trạng thái hiện tại, bản đồ code, cách kiểm thử, bẫy đã gặp, việc tiếp theo** (đọc đầu tiên khi tiếp tục dự án) |
| [benchmarks.md](benchmarks.md) | Số đo theo từng task (thời gian, SSIM, hook, fps render) |

## Quyết định chính (tóm tắt)

1. **Ngôn ngữ:** Python 3.12 cho cả hai khối (numpy + numba để tính nhanh, skia-python để vẽ chống răng cưa, ffmpeg để xuất video). UI ban đầu dùng **Gradio** (chạy trên trình duyệt, không phải viết frontend).
2. **Thuật toán v1:** Greedy có cải tiến (chuẩn ngành, dễ hiểu, cho ra một sợi chỉ liên tục). **v2:** tối ưu "binary linear / least squares" theo hướng của Roy Hachnochi để so sánh chất lượng. Từ task 5.5, mặc định là greedy + tinh chỉnh (`refine.after_greedy`); v2 (`algorithm: linear`) là lựa chọn (09 §A.4).
3. **Số đinh:** preset tune sẵn cho **200, 240, 300, 360, 400** (200 khớp video mẫu); số đinh tuỳ ý 60–600 (tối đa 600) với tham số gợi ý tự động (03 §4.5.1), video tự thu nhỏ đầu đinh / giãn nhãn khi khung dày đinh.
4. **Một mô hình tối màu dùng chung:** thuật toán và bộ render dùng **cùng một công thức chồng chỉ** (mỗi sợi phủ thêm opacity α theo kiểu nhân), nhờ vậy preview của thuật toán giống hệt khung hình cuối của video.
5. **Video:** render offline từng frame (không real-time) để đạt chất lượng cao; lớp chỉ được vẽ **tích lũy** (chỉ vẽ thêm các đường mới mỗi frame) nên hàng nghìn đường vẫn nhanh.
6. **Bàn tay:** mô phỏng **tay người thợ đi chỉ qua từng đinh** (kéo căng, vòng đinh, giật căng), không làm tờ hướng dẫn hay tay dò hàng của video mẫu. v1 dùng sprite PNG nhiều tư thế, render từ mô hình 3D tay nữ trẻ (Blender + MPFB2, CC0) bằng script, đổi được nail, vòng tay và nhẫn qua config. Chuyển động theo quỹ đạo easing, có bóng đổ theo độ cao tay. Ở tốc độ cao, video giống **timelapse quay người thợ thật**: cử chỉ đầy đủ lập theo thời gian thật rồi lấy mẫu theo frame, nhịp không đều (mỏi tay, nghỉ tay) (04 §5.5.1, §7.1).
7. **UI:** Gradio (`python -m stringart ui`): 3 bước ảnh + crop → sinh thứ tự (preview cập nhật dần) → video. Bước 3 ghép cảnh từ các phần (bố cục, nền bàn, bàn tay, Draw Speed) và lưu thành preset cảnh / preset Draw Speed (04 §10).

## Cách dùng bộ tài liệu này

- Đọc theo thứ tự 01, 02, 03, 04, sau đó làm theo `05-roadmap.md`, mỗi task có tiêu chí nghiệm thu.
- Nếu dùng AI assistant trong VS Code (Copilot, Claude Code…), có thể đưa từng file spec vào context và yêu cầu implement từng task của roadmap.
