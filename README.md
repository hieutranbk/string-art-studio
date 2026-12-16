# StringArt Studio

Sinh string art tròn từ ảnh (thứ tự nối đinh) và xuất video mô phỏng quá trình đan, có bàn tay người thợ đi chỉ qua từng đinh (kiểu timelapse).

**Trạng thái:** Generator, Simulator, bàn tay và UI Gradio đã chạy được; giai đoạn 4 tạm dừng sau task 4.1. Tiếp tục dự án: đọc [`docs/08-handoff.md`](docs/08-handoff.md).

## Bắt đầu (Windows)
**Chỉ muốn dùng:** cài Python 3.12 64-bit, tải repo rồi nhấp đúp **`run.bat`**. Lần đầu tự tạo môi trường (vài phút), sau đó mở giao diện trên trình duyệt. Hướng dẫn đầy đủ: [`docs/10-user-guide.md`](docs/10-user-guide.md).

Lập trình:
```powershell
.\scripts\setup.ps1          # tạo .venv, cài thư viện, chạy test
.\.venv\Scripts\Activate.ps1
python -m stringart --help
python -m stringart ui       # giao diện web: tải ảnh, crop, sinh thứ tự, render video, tải file
```

Dùng bằng dòng lệnh:
```powershell
python -m stringart generate anh.jpg -c configs\generator\portrait_200.yaml -o outputs\anh   # --pins 600 … để đổi số đinh
python -m stringart render outputs\anh\anh.stringart.json --preset topdown_wood_vertical       # --preview, --duration 30
```
Preset cảnh: `configs/scene/` (`topdown_wood_vertical`, `topdown_wood_landscape`, `horizontal_wood`, `minimal_bg`); preset Draw Speed: `configs/scene/speed/`.
Yêu cầu: Python 3.12, Git, FFmpeg (`winget install Gyan.FFmpeg`), VS Code + extension Claude Code.

## Làm việc với Claude Code
- `CLAUDE.md`: hướng dẫn dự án Claude tự đọc mỗi phiên.
- Lệnh tắt trong `.claude/commands/`:
  - `/next`: xem tiến độ, gợi ý task tiếp theo
  - `/task 1.2`: implement một task trong `docs/05-roadmap.md`
  - `/bench`: benchmark Generator, ghi `docs/benchmarks.md`
  - `/render-preview <file.stringart.json>`: render nhanh video và tự xem frame
- Agent `spec-reviewer` (`.claude/agents/`): review code so với spec sau mỗi task lớn.

## Tài liệu
Xem `docs/README.md`.
