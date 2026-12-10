---
description: Implement một task trong docs/05-roadmap.md (ví dụ /task 1.5)
argument-hint: <mã task, ví dụ 1.5>
---
Implement task **$ARGUMENTS** trong `docs/05-roadmap.md`.

1. Đọc dòng task $ARGUMENTS và tiêu chí nghiệm thu của nó; đọc phần spec liên quan trong `docs/` (03 cho generator, 04 cho render, 02 cho cấu trúc/schema).
2. Kiểm tra code hiện có trong `src/stringart/` để không làm trùng.
3. Trình bày kế hoạch ngắn: file tạo/sửa, test sẽ viết, cách kiểm tra nghiệm thu. Nếu có điểm mơ hồ trong spec, hỏi tôi trước.
4. Viết test + code; chạy `python -m pytest -q -m "not slow"` và `python -m ruff check src tests`.
5. Kiểm tra tiêu chí nghiệm thu (tạo output trong `outputs/` nếu là ảnh/video, báo đường dẫn).
6. Đánh dấu `[x]` cho task trong roadmap, ghi benchmark vào `docs/benchmarks.md` nếu có số liệu.
7. Tóm tắt thay đổi bằng tiếng Việt và đề xuất commit message (chưa commit).
