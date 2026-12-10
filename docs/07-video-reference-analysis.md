# 07. Phân tích video mẫu `SampleOfMakingStringArt.mp4`

## Thông số kỹ thuật
- Độ phân giải 1080×1920 (dọc 9:16, chuẩn Reels/TikTok/Shorts), 30 fps, dài ~24 s.

## Diễn biến (theo thời gian)
| Thời điểm | Nội dung | Ghi chú cho mô phỏng |
|---|---|---|
| 0–~3 s | Cận cảnh **nhìn ngang** hàng đinh đồng đóng trên mép khung trắng, ngón tay chạm vào đinh/chỉ | Mô phỏng 2D top-down không tái hiện được góc ngang; thay bằng zoom cận vành đinh, hoặc cho phép **chèn clip intro quay thật** |
| ~4 s | Chuyển sang góc **từ trên xuống**, khung tròn trên bàn gỗ sáng, mới vài chục dây | Dây đầu tiên rõ từng sợi, cho người xem hiểu cách làm (speed ramp chậm đầu) |
| ~6–10 s | Dây tăng nhanh, các mảng tối hình thành (tóc), lộ hình oval khuôn mặt | Tốc độ tăng mạnh (timelapse) |
| ~10–20 s | Khuôn mặt rõ dần, mảng tối đậm hơn | Hook "nhận ra khuôn mặt" ở khoảng 40% thời lượng |
| ~20–24 s | Hoàn thiện, chân dung cô gái tóc dài, tay vẫn đang thao tác | Mô phỏng nên thêm vài giây giữ khung cuối sạch không tay |

## Yếu tố hình ảnh cần tái hiện
- **Khung:** đĩa trắng ngà, **vành màu kem** có số thứ tự đinh mỗi 5 đinh; **200 đinh**; số 200/1 ở đáy (đỏ), 50 bên phải (xanh), 100 ở đỉnh (đỏ), 150 bên trái; đánh số tăng **ngược chiều kim đồng hồ** khi nhìn từ trên.
- **Chỉ:** màu xanh đen (navy), mảnh; vùng dày đặc thành mảng gần như đặc.
- **Bàn:** gỗ sáng vân dọc, vài đốm nhỏ; bóng mờ dưới khung.
- **Tờ giấy:** vài tờ A4 xếp chồng, lệch góc trên trái, in bảng số thứ tự đinh dạng lưới nhiều cột. *Không tái hiện trong mô phỏng (quyết định 2026-12-10).*
- **Tay:**
  - Tay đi chỉ thò vào từ mép trái hoặc mép phải/dưới, cẳng tay thấy rõ, móc chỉ ở vành. **Mô phỏng lấy ý này làm trọng tâm** (04 §5).
  - Tay còn lại đặt trên tờ giấy (ngón tay dò hàng), có đeo nhẫn. *Không tái hiện; thay bằng tay giữ chỉ tuỳ chọn (04 §5.1).*
- **Camera:** cố định trên cao (có thể là tripod), không zoom trong phần đan; video đã được tua nhanh.
- **Ánh sáng:** tự nhiên, dịu, hơi ấm, bóng mềm.

## Kết luận cho thiết kế
1. Video mẫu chỉ là tham khảo. Preset mặc định `topdown_wood_vertical` lấy bố cục, khung, bàn, chỉ, camera và nhịp từ video mẫu (04 §10), nhưng phần tay là **tay người thợ đi chỉ qua từng đinh** (04 §5), không có tờ hướng dẫn và tay dò hàng.
2. Generator preset mặc định: **200 đinh**, ~3.000–4.000 dây, chỉ navy `#1d2433` trên nền `#f7f5ef`.
3. Draw Speed mặc định: `target_duration_s = 24`, profile `ramp` (chậm 10–15 dây đầu, rồi tua nhanh). Ở các preset có tay, `cruise_slowdown: 0.3` làm khuôn mặt nhận ra được ở ~35% thời lượng, giống video mẫu (task 3.9, docs/04 §11).
4. Có tuỳ chọn chèn intro quay thật (ffmpeg concat, tự scale/crop về 1080×1920).
