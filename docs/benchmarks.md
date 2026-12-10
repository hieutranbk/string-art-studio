# Benchmarks

Ghi kết quả mỗi lần chạy `/bench` (mới nhất ở trên). Máy: _(điền CPU/RAM)_

| Ngày | Commit | Config | Ảnh | Đinh | Dây | Thời gian (s) | MSE | SSIM | Chỉ (m) | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-10 | (task 1.6) | default.yaml | astronaut, crop mặt (110,0,300) | 200 | 4000 | 0,48 | 0,0315 | 0,477 | 1493 | export (JSON/TXT/preview 2048/compare) 0,84 s |
| 2026-12-10 | (task 1.6) | default.yaml | astronaut, crop giữa | 200 | 4000 | 0,66 | 0,0501 | 0,390 | 1561 | mặt nhỏ, nền nhiều chi tiết |

## Micro-benchmarks

Máy: Intel Core i7/i9 thế hệ 13–14 (Raptor Lake, family 6 model 183), 20 luồng, Windows 11, numba 0.68.1.

| Ngày | Commit | Hạng mục | Kết quả | Ghi chú |
|---|---|---|---|---|
| 2026-12-10 | (task 1.3) | `chord` Xiaolin Wu, N=200 R=600 | **0,74 µs/dây** (mục tiêu < 5 µs) | trung bình ~20k cặp ngẫu nhiên, gọi trong njit; `pytest -m slow tests/test_lines.py` |
| 2026-12-10 | (task 1.3) | `chord`, N=300 R=800 / N=400 R=1000 | 0,95 / 1,16 µs/dây | |
| 2026-12-10 | (task 1.3) | `build_line_cache` CSR | N=200 R=600: 0,05 s, 69 MB; N=300 R=600: 0,13 s, 155 MB; N=300 R=800: 0,18 s, 207 MB | ~690 px/dây ở R=600 |
| 2026-12-10 | (task 1.4) | `preprocess` astronaut 512² → R=600, CLAHE | 28 ms | d trung bình trong vòng tròn = 0,70 |
| 2026-12-10 | (task 1.5) | `solve_greedy` astronaut, N=200, 4000 dây, R=600, lw=46, sum | **0,47 s** (mục tiêu ≤ 10 s; sau JIT warm-up) | sai số có trọng số −92,7%; tương quan sau blur σ=3 với target = 0,88 |
