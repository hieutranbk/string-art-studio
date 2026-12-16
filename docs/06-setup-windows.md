# 06. Cài đặt môi trường trên Windows + VS Code

## 0. Chỉ muốn dùng (không lập trình): `run.bat`
Cần **Python 3.11–3.13 64-bit** (khuyên 3.12, tick *Add python.exe to PATH*) và mạng Internet cho lần đầu. Tải repo (git clone hoặc ZIP), rồi **nhấp đúp `run.bat`** ở thư mục gốc:
- Lần đầu: gọi `scripts\setup.ps1 -User`, tức là tự tìm Python, tạo `.venv` và cài `.[ui]`, bỏ qua thư viện dev và test. Mất vài phút tuỳ mạng; sau đó UI mở trên trình duyệt.
- Các lần sau: `scripts\ensure_env.py` so hash `pyproject.toml` và extras với file stamp `.venv\.stringart-install`. Chỉ khi khác (cập nhật repo đổi thư viện, hoặc thiếu module) mới chạy lại `pip install -e .[ui]`, rồi mở UI ngay.
- Giữ cửa sổ đen mở trong lúc dùng; đóng cửa sổ hoặc Ctrl+C để tắt. Tham số thêm chuyển cho `stringart ui`, ví dụ `run.bat --port 7861 --no-browser`.
- Lỗi thì cửa sổ dừng lại (`pause`) để đọc thông báo. Dựng lại môi trường: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -User -Recreate`.
- Không cần cài ffmpeg riêng: thiếu ffmpeg trong PATH thì dùng bản đi kèm `imageio-ffmpeg`.
- Lần đầu sinh thứ tự / render chậm hơn vài chục giây vì numba biên dịch hàm và ghi cache cạnh mã nguồn (`src\stringart\**\__pycache__`); thư mục repo cần quyền ghi (đừng đặt trong `C:\Program Files`).
- Không đóng gói bằng pyinstaller: gói kèm gradio + skia + numba/llvmlite rất nặng và cache numba cần thư mục ghi được; `run.bat` + venv đơn giản hơn và cập nhật bằng `git pull`.

## 1. Cài phần mềm nền
1. **Python 3.12 (64-bit)** từ python.org. Khi cài, tick *Add python.exe to PATH*.
   Kiểm tra: `py -3.12 --version`
2. **Git for Windows**: `winget install Git.Git`
3. **FFmpeg**: `winget install Gyan.FFmpeg` (mở lại terminal), kiểm tra `ffmpeg -version`.
4. **VS Code** + extension: *Python*, *Pylance*, *Ruff*, *Jupyter* (để thử nghiệm), *Markdown Preview Mermaid Support* (tuỳ chọn).
5. (Tuỳ chọn) **Microsoft C++ Build Tools**: chỉ cần nếu thư viện nào đó phải build từ source.

## 2. Tạo dự án
```powershell
mkdir D:\Projects\stringart-studio; cd D:\Projects\stringart-studio
git init
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Nếu PowerShell chặn script: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
```

## 3. `pyproject.toml` khởi đầu
```toml
[project]
name = "stringart"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "numpy>=1.26", "numba>=0.60", "opencv-python>=4.9", "Pillow>=10",
  "scikit-image>=0.22", "scipy>=1.12", "skia-python>=87.6", "pydantic>=2.6", "PyYAML>=6",
  "typer>=0.12", "imageio-ffmpeg>=0.5", "reportlab>=4", "tqdm>=4.66",
]
[project.optional-dependencies]
ui  = ["gradio>=4"]
dev = ["pytest>=8", "pytest-benchmark", "ruff", "mypy"]
extra = ["rembg", "mediapipe"]

[project.scripts]
stringart = "stringart.cli:app"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 110
```
Cài: `pip install -e ".[dev,ui]"`

> Nếu `numba` chưa có wheel cho bản Python mới nhất, dùng Python 3.12.

## 4. Cấu hình VS Code (`.vscode/`)

`settings.json`
```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}\\.venv\\Scripts\\python.exe",
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["tests"],
  "[python]": { "editor.defaultFormatter": "charliermarsh.ruff", "editor.formatOnSave": true },
  "files.exclude": { "**/__pycache__": true, "cache": true }
}
```

`launch.json`
```json
{
  "version": "0.2.0",
  "configurations": [
    { "name": "Generate", "type": "debugpy", "request": "launch", "module": "stringart.cli",
      "args": ["generate", "tests/data/portrait1.jpg", "-c", "configs/generator/default.yaml", "-o", "outputs/p1"],
      "env": { "NUMBA_DISABLE_JIT": "0" } },
    { "name": "Generate (debug, no JIT)", "type": "debugpy", "request": "launch", "module": "stringart.cli",
      "args": ["generate", "tests/data/portrait1.jpg", "--max-lines", "50", "-o", "outputs/debug"],
      "env": { "NUMBA_DISABLE_JIT": "1" } },
    { "name": "Render preview", "type": "debugpy", "request": "launch", "module": "stringart.cli",
      "args": ["render", "outputs/p1/portrait1.stringart.json", "-s", "configs/scene/topdown_wood_vertical.yaml", "--preview"] },
    { "name": "UI", "type": "debugpy", "request": "launch", "module": "stringart.ui.app" }
  ]
}
```
Mẹo: đặt `NUMBA_DISABLE_JIT=1` để breakpoint được vào bên trong hàm numba (chạy chậm, chỉ dùng với ít dây).

## 5. `.gitignore`
```
.venv/
__pycache__/
cache/
outputs/
*.mp4
.ipynb_checkpoints/
```

## 6. Lệnh thường dùng (sau khi implement)
```powershell
stringart generate photo.jpg --pins 200 --max-lines 4000 --line-weight 46 -o outputs\photo
stringart generate photo.jpg -c configs\generator\portrait_200.yaml --pins 600 -o outputs\photo600   # số dây / độ đậm / khoảng cách tự theo gợi ý; --min-distance để đặt tay
stringart generate photo.jpg -c configs\generator\default.yaml -o outputs\photo --crop 110,0,300 --seed 1 --name photo_face
stringart generate photo.jpg -c configs\generator\portrait_200.yaml -a linear -o outputs\photo_v2   # thuật toán v2 (LS + refine + một sợi)
stringart generate photo.jpg -c configs\generator\portrait_200.yaml --no-refine -o outputs\photo_fast   # greedy thuần, ~10 lần nhanh hơn
# Tuỳ chọn khác: --quiet (tắt thanh tiến độ); -a/--algorithm greedy|linear; --refine/--no-refine (refine.after_greedy, mặc định bật). Lỗi config/crop: in thông báo, thoát mã 2.
stringart guide outputs\photo\photo.stringart.json   # dựng lại tờ hướng dẫn PDF (generate đã tự ghi)
stringart render outputs\photo\photo.stringart.json -s configs\scene\topdown_wood_vertical.yaml --duration 24
stringart render outputs\photo\photo.stringart.json --lines-per-second 15 --preset minimal_bg
stringart render outputs\photo\photo.stringart.json --preset topdown_wood_vertical --music nhac.mp3   # tiếng móc chỉ + nhạc nền (--no-audio để tắt)
stringart render outputs\photo\photo.stringart.json --preset horizontal_wood --preview -o outputs\photo\draft.mp4
# render: -s <yaml> | --preset <tên trong configs/scene>, --duration | --lines-per-second, --preview (1/2, 15 fps), -o, -q.
# Ghi kèm <tên>.thumb.png và <tên>.markers.json.
python -m stringart ui            # mở UI trên trình duyệt (http://127.0.0.1:7860); --port, --no-browser, --share
pytest -q
```

### UI (Gradio)
- `python -m stringart ui` mở trình duyệt tại http://127.0.0.1:7860. Tuỳ chọn: `--port 7861`, `--no-browser`, `--share` (link công khai gradio.live, mặc định tắt).
- Kết quả mỗi lần sinh trong UI: `outputs/ui/<tên ảnh>_<thời điểm>/`. Preset cảnh lưu từ UI: `configs/scene/<tên>.yaml`; preset Draw Speed: `configs/scene/speed/<tên>.yaml`.
- Thiếu Gradio (`ImportError`): `python -m pip install -e ".[ui]"`.
- Người dùng không lập trình: nhấp đúp `run.bat` (§0).

## 7. Lưu ý riêng cho Windows
- Đường dẫn: luôn dùng `pathlib.Path`; không ghép chuỗi bằng `/`.
- Pipe sang ffmpeg: mở `subprocess.Popen(..., stdin=PIPE)`, ghi `bytes` và đóng stdin rõ ràng; ưu tiên lấy đường dẫn ffmpeg từ `shutil.which("ffmpeg")`, fallback `imageio_ffmpeg.get_ffmpeg_exe()`.
- Numba song song (`parallel=True`) dùng TBB/OpenMP có sẵn trong wheel; nếu lỗi thì đặt `NUMBA_THREADING_LAYER=workqueue`.
- Font: đặt file `.ttf` trong `assets/fonts/` thay vì dựa vào font hệ thống.
- Windows Defender có thể làm chậm lần chạy đầu (quét cache numba); có thể thêm thư mục dự án vào exclusion.

## 8. Xử lý sự cố

### `Program 'python.exe' failed to run: The specified executable is not a valid application for this OS platform`
File `.venv\Scripts\python.exe` bị hỏng (thường là 0 byte do lần tạo venv trước bị lỗi hoặc ngắt giữa chừng), hoặc venv được tạo từ một Python không chạy được.
1. Chẩn đoán:
   ```powershell
   Get-Item .\.venv\Scripts\python.exe | Select-Object Length   # 0 nghĩa là hỏng
   py -0p                                                        # các Python đã cài
   where.exe python
   ```
2. Sửa: chạy lại `.\scripts\setup.ps1 -Recreate` (script tự xoá và tạo lại `.venv`, tự tìm Python 3.11–3.13 64-bit chạy được).
3. Nếu script báo không tìm thấy Python: cài Python 3.12 64-bit (`winget install Python.Python.3.12`), mở lại terminal, chạy lại. Có thể chỉ định trực tiếp: `.\scripts\setup.ps1 -Python "C:\...\python.exe"`.
4. Tránh dùng bản Python của Microsoft Store (`...\WindowsApps\python.exe`). Nếu `where.exe python` trả về đường dẫn này, tắt nó trong *Settings → Apps → Advanced app settings → App execution aliases*.
5. Không đặt dự án trong thư mục OneDrive đang đồng bộ, và không copy `.venv` từ máy khác.

### `running scripts is disabled on this system`
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, sau đó mở lại terminal.

## 9. Blender + MPFB2 (chỉ cần khi sinh lại sprite tay)
Video không cần Blender: bộ sprite đã render sẵn ở `assets/hands/young_female/`. Chỉ cài khi muốn đổi tư thế, dáng tay hoặc thêm phụ kiện (docs/04 §5.2).
```powershell
winget install --id BlenderFoundation.Blender -e          # Blender 5.x
$B = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
& $B --online-mode -c extension sync
& $B --online-mode -c extension install mpfb --enable     # MPFB2 (MakeHuman), assets CC0
# render thô (~2,5 phút: 12 tư thế/khung + 5 mức cánh tay) rồi đóng gói vào assets/
& $B -b --python scripts/hands/blender_hand.py -- cache/hands_raw            # thêm tên tư thế để render một phần
python scripts/hands/pack_hand_sprites.py cache/hands_raw assets/hands/young_female
# bộ nghiêng cho cảnh 3/4 (~6 phút: 12 góc × 17 tư thế / mức), cần bộ top-down ở trên
& $B -b --python scripts/hands/blender_hand.py -- cache/hands_tilt35 --tilt 35
python scripts/hands/pack_hand_sprites.py --tilt cache/hands_tilt35 assets/hands/young_female/tilt35 assets/hands/young_female
# chế độ cinematic (task 5.11, thử nghiệm): tay Blender từng frame cho intro, rồi ghép vào video
python -m stringart cinematic-track outputs/p1/portrait1.stringart.json --preset topdown_wood_landscape -o cache/cine
& $B -b --python scripts/hands/blender_cinematic.py -- cache/cine
python -m stringart render outputs/p1/portrait1.stringart.json --preset topdown_wood_landscape --hand-frames cache/cine
```
- Cinematic: `cinematic-track` và `render` phải cùng cảnh và tuỳ chọn (`--preview`, `--duration`…); sai kích thước / fps / phụ kiện thì `render` báo lỗi. `--start` / `--end` chọn đoạn khác intro. Blender chạy lại thì bỏ qua frame đã có (`--force` để render lại).
- Nếu không có `--online-mode`, Blender báo "Online access required" và không tải được extension.
- Script Blender dùng Python của Blender (`bpy`, `bl_ext.blender_org.mpfb`); không import gì từ venv của dự án.
