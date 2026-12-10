---
description: Render nhanh video preview từ một file .stringart.json
argument-hint: <đường dẫn .stringart.json> [scene yaml]
---
Render preview (độ phân giải 1/2, 15 fps) cho: $ARGUMENTS
Nếu không chỉ scene, dùng `configs/scene/topdown_wood_vertical.yaml` (hoặc `minimal_bg.yaml` nếu bàn tay chưa implement).

Sau khi render:
- Báo đường dẫn video và thời gian render (frame/s).
- Trích 4 frame ở 10%, 40%, 70%, 100% bằng ffmpeg vào cùng thư mục, xem chúng và nhận xét ngắn: bố cục, độ tối của chỉ so với preview.png, tay (nếu có) có bất thường không.
