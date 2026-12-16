# 10. Hướng dẫn cài đặt và sử dụng StringArt Studio

StringArt Studio biến một tấm ảnh (thường là chân dung) thành **tranh chỉ quấn đinh trên khung tròn**. Phần mềm làm ba việc:

1. Tính **thứ tự nối đinh**: sợi chỉ đi từ đinh nào sang đinh nào để tạo thành bức ảnh.
2. In **tờ hướng dẫn PDF** để bạn quấn tranh thật theo từng bước.
3. Xuất **video mô phỏng** quá trình đan có bàn tay người thợ, có thể kèm âm thanh. Video hợp để đăng mạng xã hội.

Tài liệu này dành cho người dùng. Người lập trình xem thêm [06-setup-windows.md](06-setup-windows.md) và [08-handoff.md](08-handoff.md).

---

## 1. Cài đặt

### 1.1. Yêu cầu
- **Windows 10/11, 64-bit.**
- **Python 3.12, bản 64-bit** (dùng được 3.11–3.13).
  - Tải ở <https://www.python.org/downloads/windows/>. Khi cài, **tick ô "Add python.exe to PATH"**.
  - Cách khác là cài bằng dòng lệnh: `winget install Python.Python.3.12`.
- **Kết nối Internet cho lần chạy đầu.** Phần mềm tải khoảng 1 GB thư viện; từ lần sau không cần mạng nữa.
- **Ổ đĩa còn trống khoảng 3 GB** cho thư viện và video xuất ra.
- **Không cần cài ffmpeg riêng**, vì phần mềm đã có sẵn một bản đi kèm.

### 1.2. Lấy phần mềm
Chọn một trong hai cách:
- **Có Git:**
  ```powershell
  git clone <địa chỉ repo> stringart-studio
  ```
- **Không có Git:** tải file ZIP của repo về, rồi giải nén vào một thư mục bạn có quyền ghi, ví dụ `D:\stringart-studio`.

> Không đặt thư mục phần mềm trong `C:\Program Files`. Phần mềm cần ghi cache và kết quả ngay trong thư mục của nó.

### 1.3. Chạy lần đầu
Mở thư mục phần mềm và **nhấp đúp `run.bat`**. Một cửa sổ đen hiện ra:

1. **Lần đầu tiên:** phần mềm tự tìm Python, tạo môi trường riêng (thư mục `.venv`) và cài thư viện. Việc này mất từ vài phút tới khoảng 15 phút, tuỳ tốc độ mạng.
2. Khi cài xong, trình duyệt tự mở giao diện tại <http://127.0.0.1:7860>.
3. **Các lần sau:** nhấp đúp `run.bat`, giao diện mở sau vài giây.

Một số lưu ý khi dùng:
- **Giữ cửa sổ đen mở** trong lúc dùng phần mềm. Muốn tắt thì đóng cửa sổ đó hoặc bấm `Ctrl+C`.
- Phần mềm chỉ chạy trên máy bạn (`127.0.0.1`); ảnh của bạn không được gửi lên mạng.
- **Lần sinh thứ tự đầu tiên chậm hơn bình thường** (thêm khoảng 10–30 giây) vì phần mềm phải biên dịch một số hàm tính toán. Từ lần sau sẽ nhanh hơn.

### 1.4. Cập nhật phần mềm
- **Nếu tải bằng Git:** chạy `git pull` trong thư mục phần mềm.
- **Nếu tải bằng ZIP:** tải bản mới và giải nén đè lên bản cũ. Giữ lại thư mục `outputs\` và các preset bạn đã lưu trong `configs\scene\`.

Lần chạy `run.bat` tiếp theo sẽ tự cài thêm thư viện nếu bản mới cần.

### 1.5. Tuỳ chọn khi chạy
Muốn dùng tuỳ chọn thì chạy `run.bat` từ cửa sổ dòng lệnh (PowerShell hoặc cmd) trong thư mục phần mềm:
```powershell
.\run.bat --port 7861         # dùng cổng khác khi cổng 7860 đang bận
.\run.bat --no-browser        # không tự mở trình duyệt; tự vào http://127.0.0.1:7860
```

---

## 2. Sử dụng giao diện

Giao diện có ba cột, làm lần lượt từ trái sang phải: **1. Ảnh và khung crop**, **2. Sinh thứ tự nối đinh**, **3. Video mô phỏng**.

### 2.1. Chọn ảnh tốt
- **Chân dung rõ mặt** cho kết quả tốt nhất: mặt chiếm phần lớn khung, ánh sáng có sáng tối rõ ràng.
- **Nền đơn giản.** Tốt nhất là ảnh PNG đã tách nền (nền trong suốt).
- Ảnh quá tối, ngược sáng, hay mặt quá nhỏ sẽ cho tranh kém rõ.
- Chỉ dùng ảnh bạn có quyền sử dụng.

### 2.2. Bước 1: Ảnh và khung crop
1. **Tải ảnh lên** ô *Ảnh gốc*: kéo thả, bấm để chọn file, hoặc dán từ clipboard.
2. Chọn kiểu **Crop vuông**:
   - **Tự động theo khuôn mặt** (mặc định): tìm khuôn mặt và đặt mặt vào giữa.
   - **Giữa ảnh**: lấy hình vuông lớn nhất ở giữa ảnh.
   - **Thủ công**: tự đặt khung. Lăn chuột để phóng to hoặc thu nhỏ quanh con trỏ, kéo để di chuyển ảnh, nhấp đúp để ảnh vừa khung.
3. Ô **Vùng sẽ đan (sáng)** cho thấy phần ảnh nằm trong khung tròn. Đây là phần sẽ thành tranh.

### 2.3. Bước 2: Sinh thứ tự nối đinh

**Preset số đinh.** Đây là bộ thông số đã chỉnh sẵn:

| Preset | Dùng khi |
|---|---|
| `portrait_200` (mặc định) | Chân dung đen trắng, 200 đinh: dễ đóng, quấn nhanh |
| `portrait_240`, `portrait_300`, `portrait_360`, `portrait_400` | Nhiều đinh hơn: chi tiết hơn, nhưng quấn lâu hơn |
| `color_400` | Tranh nhiều màu chỉ |

**Các thông số chỉnh tay:**

| Thông số | Ý nghĩa |
|---|---|
| **Số đinh** (60–600) | Kéo thanh này thì số dây, độ đậm và khoảng cách đinh tự nhảy về giá trị gợi ý. Dòng chữ bên dưới cho biết khoảng cách thật giữa hai đinh và cảnh báo khi đinh quá dày, khó đóng. |
| **Đường kính khung (mm)** | Kích thước khung thật bạn định làm. |
| **Số dây tối đa** | Nhiều dây thì tranh đậm và chi tiết hơn, nhưng quấn lâu hơn. |
| **Độ đậm một dây** | Mỗi dây làm ảnh tối đi bao nhiêu. Chỉ dày, màu sẫm thì đặt cao hơn. |
| **Khoảng cách đinh tối thiểu** | Không nối hai đinh quá gần nhau. Dây quá ngắn không tạo nên hình. |
| **Tương phản (gamma)** | Lớn hơn 1 thì ảnh tối hơn và đậm hơn. |
| **Tăng tương phản cục bộ (CLAHE)** | Làm rõ chi tiết ở các vùng phẳng. |
| **Nền đã tách** | Chỉ dùng khi ảnh là PNG nền trong suốt. *Sáng* giữ chi tiết bóng đổ tốt hơn; *Tối* làm tóc và da sáng nổi khối hơn. |
| **Thuật toán** | *Greedy*: nhanh nhất. *Greedy + tinh chỉnh*: đẹp hơn, chậm hơn khoảng 10 giây. *Tối ưu tuyến tính v2*: chậm nhất, thử khi muốn so sánh. |

**Chỉ màu** (mục *Chỉ màu*):
- **Một màu:** tranh chỉ đen trên khung sáng. Đây là kiểu truyền thống.
- **Nhiều màu, palette tự động:** chọn số màu chỉ từ 2 đến 6 (luôn gồm màu đen); phần mềm tự chọn màu hợp với ảnh.
- **Nhiều màu, tự chọn màu chỉ:** tick các màu bạn có sẵn. Màu đen luôn có.
- Bấm **Xem trước palette** để xem ảnh sẽ được tái tạo bằng các màu đó trông thế nào.
- Tranh nhiều màu cần mặt khung sáng. Ảnh màu đã tách nền cho kết quả đẹp nhất.

Bấm **Sinh thứ tự**. Ô *Preview* vẽ dần tranh trong lúc tính. Thời gian tính:
- 200 đinh: khoảng vài giây tới 10 giây.
- 600 đinh hoặc nhiều màu: có thể mất vài phút.

Khi xong, mục **Tải về** có các file sau:

| File | Nội dung |
|---|---|
| `*.stringart.json` | Thứ tự nối đinh đầy đủ. Dùng để render video, hoặc mở lại sau này. |
| `*.sequence.txt` | Danh sách số đinh, mỗi dòng một đinh. Đinh đánh số **từ 1**. Tranh nhiều màu được chia theo từng màu chỉ. |
| `*.guide.pdf` | **Tờ hướng dẫn in A4** để quấn tranh thật (xem §3). |
| `*.preview.png`, `*.compare.png` | Ảnh tranh mô phỏng, và ảnh so sánh với ảnh gốc. |

Mọi kết quả cũng được lưu trong thư mục `outputs\ui\<tên ảnh>_<thời điểm>\`.

### 2.4. Bước 3: Video mô phỏng

Bước này cần làm xong bước 2 trước.

**Preset cảnh** là bộ cấu hình có sẵn cho cả bước 3: bố cục, nền bàn, bàn tay, tốc độ và âm thanh. Chọn một preset, chỉnh từng phần nếu muốn, rồi render.

| Preset cảnh | Kiểu video |
|---|---|
| `topdown_wood_vertical` (mặc định) | Nhìn từ trên xuống, video dọc 9:16 (TikTok, Reels, Shorts), bàn gỗ, có tay và tiếng móc chỉ |
| `topdown_wood_landscape` | Nhìn từ trên xuống, video ngang 16:9, khung ở giữa |
| `horizontal_wood` | Video ngang 16:9, khung lệch phải để chừa chỗ chèn chữ bên trái |
| `tilted_wood_34` | Góc nghiêng 3/4 như quay bằng máy đặt chéo |
| `minimal_bg` | Nền trơn, không có tay, không có tiếng: bản gọn nhất |

**Bố cục và nền bàn:**
- Chọn bố cục khung hình.
- Chọn nền là bàn gỗ (6 loại gỗ, vân dọc hoặc vân ngang) hoặc màu trơn.
- Ảnh *Xem trước bố cục và nền* cập nhật ngay khi bạn đổi lựa chọn.

**Bàn tay người thợ:** bật hoặc tắt bàn tay, chọn tay phải hoặc tay trái, sơn móng (7 kiểu, có màu tự chọn), vòng tay (5 kiểu) và nhẫn. Ảnh xem trước cho thấy bàn tay sẽ trông thế nào.

**Draw Speed** (tốc độ đan trong video). Mục *Cách chạy* có bốn lựa chọn:
- **Giữ nguyên theo preset:** dùng tốc độ có sẵn của preset cảnh.
- **Tổng thời lượng video:** đặt số giây, phần mềm tự chia tốc độ cho vừa. Ví dụ 30–60 giây cho video ngắn.
- **Tốc độ đều, giây mỗi dây:** mọi dây đều mất cùng một khoảng thời gian.
- **Theo từng đoạn:** dùng bảng, mỗi dòng gồm "% số dây" và "giây mỗi dây". Ví dụ: 5% đầu chậm để người xem thấy rõ cách quấn, phần giữa rất nhanh, 5% cuối chậm lại. Để trống ô % ở dòng cuối nghĩa là "phần còn lại".

Thêm vài tuỳ chọn khác:
- **Nhịp người thật:** tốc độ lúc nhanh lúc chậm, có lúc nghỉ tay, trông tự nhiên hơn.
- Đặt tên rồi bấm **Lưu Draw Speed** để giữ cách chạy này và dùng lại cho mọi cảnh. Preset Draw Speed được lưu trong `configs\scene\speed\`.
- Dòng ước tính bên dưới cho biết độ dài video sẽ xuất ra.

**Âm thanh:**
- **Tiếng móc chỉ:** mỗi lần chỉ ôm đinh phát một tiếng tách nhỏ. Khi đan nhanh, tiếng tách chuyển thành tiếng sột soạt liên tục.
- **Nhạc nền:** tuỳ chọn, tải lên file mp3, wav hoặc m4a. Nhạc tự lặp cho đủ độ dài video và nhỏ dần ở cuối. Chỉnh âm lượng bằng thanh *Âm lượng nhạc nền* (càng âm càng nhỏ).
- Chỉ dùng nhạc bạn có quyền sử dụng nếu định đăng video lên mạng.

**Lưu preset cảnh:** đặt tên rồi bấm **Lưu preset cảnh** để giữ toàn bộ lựa chọn của bước 3 cho lần sau. Preset được lưu trong `configs\scene\<tên>.yaml`. File nhạc nền tải lên không được lưu kèm preset.

**Render:**
1. Bấm **Render xem nhanh** trước để kiểm tra bố cục và tốc độ. Bản này có nửa độ phân giải, 15 khung hình mỗi giây, nên nhanh hơn khoảng 4 lần.
2. Ưng ý rồi thì bấm **Render bản cuối**. Thanh tiến độ hiện số khung hình đã xong. Video 1080p dài 30–60 giây thường mất từ một tới vài phút.
3. Video hiện ngay trong giao diện. File MP4 có ở mục **Tải về** và nằm cạnh các file của bước 2.

---

## 3. Quấn tranh thật theo tờ hướng dẫn PDF

Mở file `*.guide.pdf` và in ra giấy A4:

- **Trang bìa** có:
  - thông số khung: đường kính, số đinh và khoảng đánh số, độ dày sợi chỉ, màu nền;
  - số dây và ước tính chiều dài chỉ cần dùng (tranh nhiều màu: danh sách màu chỉ và số dây mỗi màu);
  - ảnh tranh hoàn thành;
  - **sơ đồ vòng đinh** có đánh số. Đinh 1 nằm ở **đáy khung**, số đinh tăng **ngược chiều kim đồng hồ** khi nhìn từ mặt trước.
- **Các trang bảng:** mỗi dòng có 10 bước. Mỗi bước là số đinh tiếp theo mà sợi chỉ phải quấn qua. Ô "Xong" ở cuối dòng để đánh dấu những dòng đã làm.
- **Tranh nhiều màu** được chia thành từng phần theo màu chỉ. Mỗi phần ghi rõ màu, và bạn đổi cuộn chỉ khi sang phần mới.

Cách làm khung:
1. Chia đều số đinh trên vòng tròn có đúng đường kính đã nhập ở bước 2, rồi đánh số theo sơ đồ trên trang bìa.
2. Buộc đầu chỉ vào đinh đầu tiên của bảng.
3. Đi lần lượt theo các số trong bảng: mỗi số là một đinh, căng chỉ thẳng từ đinh trước sang đinh đó rồi ôm qua đinh.
4. Đánh dấu ô "Xong" sau mỗi dòng để khỏi lạc khi phải dừng giữa chừng.

---

## 4. Dùng bằng dòng lệnh (tuỳ chọn)

Dòng lệnh dành cho người muốn chạy hàng loạt hoặc tự động hoá. Mở PowerShell trong thư mục phần mềm và kích hoạt môi trường:
```powershell
.\.venv\Scripts\Activate.ps1
python -m stringart --help
```

**Sinh thứ tự nối đinh:**
```powershell
python -m stringart generate anh.jpg -c configs\generator\portrait_200.yaml -o outputs\anh
```
Các tuỳ chọn hay dùng:
- `--pins 300`: đổi số đinh; các thông số khác tự theo gợi ý.
- `--max-lines 4000`: số dây tối đa.
- `--crop x,y,size`: tự đặt khung crop vuông, tính bằng pixel.
- `--colors auto:4`: tranh 4 màu chỉ. Có thể liệt kê màu, ví dụ `--colors black,red,skin`.
- `--no-refine`: bỏ bước tinh chỉnh để chạy nhanh hơn.

Tên màu chỉ dùng được: `black charcoal grey dark_brown brown tan skin dark_red red coral orange gold yellow olive green dark_green teal sky_blue blue navy purple magenta pink lavender`, hoặc mã màu `#rrggbb`.

**Render video:**
```powershell
python -m stringart render outputs\anh\anh.stringart.json --preset topdown_wood_vertical --duration 45
python -m stringart render outputs\anh\anh.stringart.json --preset horizontal_wood --preview           # bản xem nhanh
python -m stringart render outputs\anh\anh.stringart.json --preset topdown_wood_vertical --music nhac.mp3
```
Các tuỳ chọn:
- `--duration`: tổng thời lượng video, tính bằng giây.
- `--lines-per-second`: tốc độ đan, tính bằng số dây mỗi giây.
- `--audio` / `--no-audio`: bật hoặc tắt âm thanh.
- `-o file.mp4`: đường dẫn video xuất ra.

**Các lệnh khác:**
```powershell
python -m stringart guide outputs\anh\anh.stringart.json     # in lại tờ hướng dẫn PDF
python -m stringart palette anh.jpg -k 4                     # chỉ xem trước palette màu chỉ
python -m stringart ui                                       # mở giao diện (như run.bat)
```

---

## 5. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `run.bat` báo **không tìm thấy Python** | Cài Python 3.12 64-bit (§1.1), nhớ tick *Add python.exe to PATH*. Đóng cửa sổ cũ rồi chạy lại `run.bat`. |
| Lần đầu báo **pip install failed** | Kiểm tra mạng Internet và chạy lại `run.bat`; phần mềm sẽ cài tiếp từ chỗ dở. |
| Lỗi lạ sau khi cập nhật, hoặc thư mục `.venv` hỏng | Dựng lại môi trường: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -User -Recreate`. |
| Trình duyệt không tự mở | Tự vào <http://127.0.0.1:7860>, hoặc dùng cổng ghi trong cửa sổ đen. |
| Cổng 7860 đang bận | Chạy `.\run.bat --port 7861`. |
| Lần sinh đầu tiên rất chậm | Bình thường: phần mềm đang biên dịch hàm tính toán. Windows Defender cũng có thể làm chậm lần đầu; có thể thêm thư mục phần mềm vào danh sách loại trừ. |
| Tranh nhạt hoặc thiếu chi tiết | Tăng *Số dây tối đa* hoặc *Độ đậm một dây*, tăng *gamma*, bật *CLAHE*, hoặc crop sát mặt hơn. |
| Tranh bết đen | Giảm *Độ đậm một dây* hoặc *Số dây tối đa*, giảm *gamma*. |
| Cảnh báo **đinh quá dày** | Tăng *Đường kính khung* hoặc giảm *Số đinh*. Ví dụ 600 đinh cần khung khoảng 580 mm trở lên. |
| Video quá dài hoặc quá ngắn | Ở *Draw Speed*, chọn *Tổng thời lượng video* và đặt số giây mong muốn. |
| Render lỗi | Đọc thông báo trong giao diện và trong cửa sổ đen. Thử *Render xem nhanh* với preset `minimal_bg` để khoanh vùng lỗi. |

---

## 6. Thư mục quan trọng

| Thư mục | Nội dung |
|---|---|
| `outputs\` | Mọi kết quả: JSON, TXT, PDF, ảnh, MP4. Kết quả từ giao diện nằm trong `outputs\ui\`. |
| `configs\generator\` | Preset số đinh (bước 2). |
| `configs\scene\` | Preset cảnh (bước 3), gồm cả preset bạn tự lưu. |
| `configs\scene\speed\` | Preset Draw Speed. |
| `.venv\` | Môi trường Python riêng của phần mềm. Xoá thư mục này thì lần chạy `run.bat` sau sẽ cài lại từ đầu. |
