---
description: Chạy benchmark Generator trên bộ ảnh test và ghi kết quả
argument-hint: [config yaml, mặc định configs/generator/default.yaml]
---
Chạy Generator trên mọi ảnh trong `tests/data/` (bỏ qua ảnh tổng hợp nhỏ) với config `$ARGUMENTS` (mặc định `configs/generator/default.yaml`).

- Output vào `outputs/bench/<tên ảnh>/`.
- Thu thập: số đinh, số dây thực tế, thời gian, MSE, SSIM, chiều dài chỉ.
- Thêm một bảng mới (có ngày, commit hash nếu có, config) vào `docs/benchmarks.md`; so sánh với lần chạy trước nếu có và nêu chênh lệch.
- Báo đường dẫn các ảnh `compare.png` để tôi xem bằng mắt.
