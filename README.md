# StringArt Studio

Sinh string art tròn từ ảnh (thứ tự nối đinh) và xuất video mô phỏng quá trình đan.

## Bắt đầu (Windows)
```powershell
.\scripts\setup.ps1          # tạo .venv, cài thư viện, chạy test
.\.venv\Scripts\Activate.ps1
python -m stringart --help
```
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
