# CLAUDE.md: StringArt Studio

Phần mềm sinh **string art tròn** từ ảnh (thứ tự nối đinh) và xuất **video mô phỏng quá trình đan** có bàn tay người.
Người dùng giao tiếp bằng **tiếng Việt**; trả lời bằng tiếng Việt, còn code, comment, tên biến và commit message viết bằng tiếng Anh.

## Trạng thái hiện tại
Giai đoạn 0–3 xong; giai đoạn 4: 4.1 (Gradio UI), 4.2 (tờ hướng dẫn PDF `generator/guide.py`, CLI `guide`) 4.3 (âm thanh `render/audio.py`, khối `audio:`) và 4.5 (`run.bat` + `scripts/ensure_env.py`) xong, còn 4.4; giai đoạn 5A (generator v2, 5.1–5.5) xong, mặc định mới greedy + refine; 5B: 5.7–5.10 xong (sprite tay relight theo hướng sáng cảnh; `hands.json` v3 hai lớp: cánh tay theo mức với tới + chuỗi khung; cảnh nghiêng 3/4 `view.tilt_deg` + bộ sprite `tilt35`); 5.11 xong (thử nghiệm: tay Blender từng frame, `cinematic-track` + `render --hand-frames`), 5C: 5.12–5.13 xong (mô hình lọc màu nhiều kênh, `darkness.render_transmission`; palette chỉ màu `palette.py`, CLI `palette`; 5.14 solver `multicolor.py`; 5.15 schema `*.stringart.json` v2 `threads` + `order`, `generate --colors`; 5.16 renderer màu `ColorThreadCanvas` + tay đổi chỉ; 5.17 UI chỉ màu + preset `color_400`): 5C xong. Phiên mới: đọc `docs/08-handoff.md` trước (trạng thái, bản đồ code, cách kiểm thử UI, các bẫy đã gặp, việc tiếp theo 4.4).

## Tài liệu nguồn (đọc trước khi code)
- `docs/08-handoff.md`: **trạng thái, bàn giao, việc tiếp theo**
- `docs/README.md`: tổng quan, các quyết định chính
- `docs/02-architecture.md`: stack, cấu trúc thư mục, **schema `*.stringart.json`**, config
- `docs/03-algorithm-spec.md`: Generator (preprocess, mô hình tối màu, greedy, metrics, export)
- `docs/04-simulation-video-spec.md`: Simulator (lớp cảnh, chỉ, tay, camera, timeline, encoder)
- `docs/05-roadmap.md`: **danh sách task + tiêu chí nghiệm thu**; đây là nguồn sự thật về tiến độ
- `docs/06-setup-windows.md`, `docs/07-video-reference-analysis.md`, `docs/benchmarks.md` (số đo theo task)

Chỉ đọc phần liên quan tới task đang làm, không cần đọc toàn bộ mỗi lần.

## Môi trường
- Windows 11, VS Code, Python 3.12 trong `.venv`. Shell có thể là PowerShell hoặc Git Bash: dùng lệnh tương thích cả hai khi có thể.
- Python trong venv: `.venv/Scripts/python.exe` (Git Bash) / `.\.venv\Scripts\python.exe` (PowerShell).
- Cài: `python -m pip install -e ".[dev,ui]"`. ffmpeg phải có trong PATH (fallback `imageio_ffmpeg.get_ffmpeg_exe()`).

## Lệnh thường dùng
```bash
python -m pytest -q                      # toàn bộ test
python -m pytest tests/test_greedy.py -q # một file
python -m ruff check src tests --fix && python -m ruff format src tests
python -m stringart --help
python -m stringart generate tests/data/portrait1.jpg -c configs/generator/default.yaml -o outputs/p1
python -m stringart render outputs/p1/portrait1.stringart.json -s configs/scene/minimal_bg.yaml --preview
python -m stringart ui                   # Gradio UI (http://127.0.0.1:7860), --port / --no-browser
python -m pytest -q -m ""                # cả test slow (ffmpeg / render)
```

## Quy ước code
- Package ở `src/stringart/`, layout theo `docs/02-architecture.md` §2. Không tự ý đổi cấu trúc; nếu cần thì hỏi trước.
- Type hints đầy đủ; docstring ngắn cho hàm public. `pathlib.Path` cho mọi đường dẫn (không ghép chuỗi `/` hay `\\`).
- Config: pydantic v2 models trong `config.py`, load từ YAML; mọi tham số có default trong model.
- Hot loop dùng `numba.njit(cache=True)`, viết hàm thuần trên mảng numpy (không object Python trong njit).
- **Index đinh 0-based trong code**; chỉ chuyển 1-based ở export và hiển thị (`docs/02` §4).
- **Một mô hình tối màu duy nhất** (`docs/03` §3): `B = Π(1 − α·coverage)`. Generator và renderer phải dùng chung hàm/hằng số, không cài đặt hai lần.
- Deterministic: mọi random đi qua `numpy.random.default_rng(seed)`.
- Không thêm dependency mới ngoài `pyproject.toml` khi chưa hỏi người dùng.
- Không copy code từ repo AGPL (roy-hachnochi/string-art); chỉ cài đặt lại từ ý tưởng.

## Quy trình làm một task
1. Đọc task trong `docs/05-roadmap.md` và phần spec liên quan.
2. Nêu kế hoạch ngắn (file sẽ tạo/sửa, cách kiểm thử) trước khi code nếu task lớn.
3. Viết test trước hoặc cùng lúc (`tests/`), dùng ảnh nhỏ tổng hợp (ví dụ 64–128px) để test chạy nhanh.
4. Implement, chạy `pytest` + `ruff` cho tới khi sạch.
5. Kiểm tra **tiêu chí nghiệm thu** của task; với output hình ảnh/video, lưu vào `outputs/` và báo đường dẫn để người dùng xem.
6. Đánh dấu `[x]` task trong `docs/05-roadmap.md`; ghi số liệu benchmark (thời gian, MSE, SSIM) vào `docs/benchmarks.md` nếu có.
7. Đề xuất commit message (Conventional Commits, ví dụ `feat(generator): greedy solver with numba`); chỉ commit khi người dùng đồng ý.

## Lưu ý
- `outputs/`, `cache/`, `*.mp4` không commit.
- Test chạm tới ffmpeg hoặc video dài đánh dấu `@pytest.mark.slow`; mặc định bỏ qua (`-m "not slow"`).
- Khi sửa spec (thay đổi thiết kế), cập nhật file trong `docs/` tương ứng trong cùng thay đổi.
- Lỗi numba khó đọc: chạy lại với `NUMBA_DISABLE_JIT=1` để debug bằng Python thuần.
- UI: logic đặt trong `src/stringart/ui/logic.py` (không import Gradio, có test); `ui/app.py` chỉ dựng widget. Kiểm thử UI thật qua `gradio_client` hoặc Chrome headless + DevTools Protocol (`docs/08-handoff.md` §5). Bẫy Gradio 6.33 (`gr.HTML` props, `gr.Progress`, `.input` vs `.change`): `docs/08-handoff.md` §6.
- File YAML trong `configs/scene/` ngoài 5 preset có sẵn (`horizontal_wood`, `minimal_bg`, `tilted_wood_34`, `topdown_wood_landscape`, `topdown_wood_vertical`), và trong `configs/scene/speed/` ngoài `tung_doan_vi_du`, là preset người dùng lưu từ UI: không sửa / commit khi chưa hỏi.
- Bash trên Windows: heredoc dài dễ hỏng ký tự `'` / `\n`; vá nhiều dòng thì ghi script Python ra file tạm rồi chạy, hoặc dùng công cụ Edit.
