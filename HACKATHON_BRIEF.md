# IT Hackathon 2026: Bài toán xếp sơ đồ cắt vải (Nesting)

> File này là đề bài đầy đủ, dành cho AI agent (Antigravity) đọc và xây dựng lời giải.
> Nguồn: "02 - Đề thi IT Hackathon 2026.docx" và "03 - Thể lệ IT Hackathon.docx" (Đoàn Khoa CNTT, ĐH Quốc tế).
> Demo/checker/leaderboard: https://it-hackathon-2026.vercel.app/
> Dataset huấn luyện: https://github.com/miqua2308/ITHackathon.git (1000 file `set_000000.json` … `set_000999.json`, có `README.md` mô tả).

---

## 0. Nhiệm vụ dành cho agent

Xây dựng **một chương trình** (khuyến nghị Python 3 + Shapely + NumPy; có thể dùng C++/Rust cho phần nặng) nhận vào một file JSON mô tả các mảnh rập và xuất ra file JSON tọa độ đặt mảnh, sao cho:

1. Lời giải **hợp lệ 100%** theo checker (một vi phạm là mất toàn bộ test đó).
2. **Số bộ n là lớn nhất có thể** (tức diện tích vải thừa WA nhỏ nhất).
3. Nếu WA bằng nhau thì **chạy nhanh hơn**.
4. Mỗi test chạy **tối đa 2 phút**.

Các deliverable cần tạo:

- `solve.py` (hoặc tương đương): `python solve.py input.json output.json`
- `checker.py`: tự viết checker độc lập bằng hình học vector, theo đúng mục 5, để kiểm tra mọi output trước khi nộp.
- `README.md`: hướng dẫn cài đặt và chạy (bắt buộc theo thể lệ).
- Script chạy hàng loạt trên 1000 file train, thống kê n, WA, tỉ lệ sử dụng vải, thời gian.
- Sau cùng (theo thể lệ chung kết): slide tối đa 12 trang, video demo tối đa 3 phút (phần này do người dùng làm, agent có thể gợi ý nội dung).

---

## 1. Đề bài

Mô phỏng khâu lập sơ đồ cắt vải trong ngành may.

- Cho một tấm vải hình chữ nhật chiều dài **L** và chiều rộng **W** (mm, số nguyên).
- Một **"bộ"** sản phẩm gồm nhiều **loại mảnh rập**, mỗi loại có số lượng cố định (`quantity`) trong một bộ.
- Mỗi mảnh là **đa giác đơn** (cạnh không tự cắt, có thể lõm, không có lỗ) hoặc **hình tròn**.
- Yêu cầu: xếp được **nhiều bộ hoàn chỉnh nhất** lên một tấm vải, với diện tích vải thừa nhỏ nhất.

Định nghĩa:

- `n` = số bộ xếp được (mọi bộ giống hệt nhau).
- `A_bộ` = tổng diện tích các mảnh của một bộ (mm²).
- `WA = L × W − n × A_bộ` (mm²).
- Vì `A_bộ` cố định nên **WA nhỏ nhất ⇔ n lớn nhất**, tức là không thể xếp thêm bộ nào nữa.
- Hai giá trị WA chênh nhau **dưới 0,01 mm²** coi là bằng nhau.

### Xếp hạng

- Lời giải có **WA nhỏ nhất thắng**.
- Nếu WA bằng nhau thì **lời giải chạy nhanh hơn thắng** (cách đo thời gian sẽ công bố sau).
- Mỗi bộ test xếp hạng riêng theo WA; xếp hạng chung tính theo **tổng WA** các bộ test.
- Test không hợp lệ hoặc vượt 2 phút: `WA = L × W` và vẫn cộng vào tổng.
- Hai tổng WA chênh nhau dưới 0,01 mm² coi là bằng nhau và xếp theo thời gian chạy.

---

## 2. Luật đặt mảnh (ràng buộc cứng)

| Ràng buộc | Chi tiết |
|---|---|
| Xoay | Mỗi mảnh xoay **góc bất kỳ** trong [0, 2π). |
| Lật | **Không được lật** (không đối xứng gương). Áo trái và áo phải là hai loại mảnh khác nhau trong dữ liệu. |
| Vị trí | Dời tới vị trí bất kỳ. |
| Nằm trong vải | Toàn bộ mảnh nằm trong hình chữ nhật đóng `[0, L] × [0, W]`. **Chạm mép được phép.** |
| Khe cắt | Khoảng cách Euclid nhỏ nhất giữa **hai mảnh bất kỳ** phải **≥ g = 1 mm**, kể cả hai mảnh cùng một bộ. Khe này **không** áp dụng giữa mảnh và mép vải. |
| Mảnh lõm | Một mảnh được nằm trong chỗ lõm của mảnh khác (hõm chữ L, T, sao lõm…) nếu khoảng cách vẫn ≥ 1 mm. |
| Bộ hoàn chỉnh | Các mảnh cùng `set_id` thuộc một bộ. Mỗi bộ phải có **đủ mọi loại mảnh với đúng `quantity`**. Không được xếp bộ dở dang. |
| Hợp lệ | **Chỉ cần một vi phạm** (kể cả bộ dở dang) ⇒ lời giải không hợp lệ, `n = 0`, `WA = L × W`. |
| Rỗng | Danh sách mảnh rỗng vẫn hợp lệ, cho `n = 0`. |

Hai mảnh giao nhau, chạm nhau hoặc nằm trong nhau có khoảng cách 0 ⇒ vi phạm. Khoảng cách đúng 1 mm vẫn hợp lệ.

---

## 3. Giới hạn và quy ước

- `L = 6000 mm`, `W = 1500 mm`.
- Mỗi bộ: tối đa **30 loại mảnh**, tổng tối đa **40 mảnh**.
- Mỗi đa giác có **3–256 đỉnh**.
- **Thời gian chạy tối đa 2 phút cho mỗi bộ test.**
- Hệ tọa độ: trục x sang phải theo chiều dài L, trục y hướng **lên** theo chiều rộng W, gốc (0,0) ở **góc dưới-trái** tấm vải. Góc quay dương là **ngược chiều kim đồng hồ**.
- Lưu ý: trục y của SVG hướng xuống, còn của đề hướng lên.

### Cam kết về dữ liệu đầu vào

- Mọi đa giác là đa giác đơn, diện tích > 0, không lỗ, đỉnh liệt kê **ngược chiều kim đồng hồ**.
- Hai đỉnh liên tiếp không trùng nhau; các đỉnh có thể thẳng hàng.
- Bán kính hình tròn là số nguyên ≥ 1.
- `L`, `W`, bán kính là số nguyên (mm). Tọa độ đỉnh là số thực, tối đa 6 chữ số thập phân.
- Một loại mảnh là ảnh gương của loại khác thì là loại riêng. Không bao giờ phải lật mảnh.

---

## 4. Định dạng dữ liệu

### 4.1 Input (JSON)

Tọa độ trong file là tọa độ riêng của từng mảnh (hệ cục bộ), **không** cho biết vị trí trên vải. Khe g = 1 mm cố định cho mọi test nên không ghi trong file.

```json
{"L": 6000, "W": 1500, "pieces": [
  {"id": "R1", "quantity": 2, "vertices": [[0,0],[60,0],[60,80],[0,80]]},
  {"id": "C1", "quantity": 1, "radius": 50}
]}
```

Mỗi loại mảnh có:

- `id`: tên loại mảnh.
- `quantity`: số lượng trong một bộ.
- `vertices`: các đỉnh `[x, y]` ngược chiều kim đồng hồ (mm, tối đa 6 chữ số thập phân), **hoặc** `radius`: bán kính hình tròn (thay cho `vertices`).

### 4.2 Output (JSON)

```json
{"placements": [
  {"set_id": 1, "piece_id": "R1", "vertices": [[...],[...]]},
  {"set_id": 1, "piece_id": "C1", "center": [260, 50]}
]}
```

Mỗi phần tử gồm:

- `set_id`: số nguyên, số thứ tự bộ.
- `piece_id`: tên loại mảnh.
- `vertices`: vị trí cuối cùng của từng đỉnh trên vải, `[[x,y], ...]`, **cùng thứ tự và cùng số lượng** với đỉnh đầu vào. Chỉ dùng cho đa giác.
- `center`: `[x, y]`, vị trí cuối cùng của tâm hình tròn. Chỉ dùng cho hình tròn.

Không cần ghi góc xoay. **Không nộp SVG hay ảnh.**

### 4.3 Ví dụ

Input một bộ gồm 2 chữ nhật R1 (60×80) và 1 hình tròn C1 (r=50).

Output hợp lệ với **n = 1**:

- R1 thứ nhất giữ nguyên chỗ cũ.
- R1 thứ hai xoay 90° quanh trọng tâm (30, 40) rồi đặt trọng tâm tại (140, 30): đỉnh (0,0) có vectơ (−30,−40) từ trọng tâm, xoay 90° thành (40,−30), cộng (140,30) ra (180,0). Ba đỉnh còn lại: (180,60), (100,60), (100,0).
- Hình tròn có tâm tại (260, 50).

```json
{"placements": [
  {"set_id": 1, "piece_id": "R1", "vertices": [[0,0],[60,0],[60,80],[0,80]]},
  {"set_id": 1, "piece_id": "R1", "vertices": [[180,0],[180,60],[100,60],[100,0]]},
  {"set_id": 1, "piece_id": "C1", "center": [260, 50]}
]}
```

Với **n = 2**: toàn bộ mảnh của set 2 dời qua phải 400 mm (set 2 gồm R1 tại `[[400,0],[460,0],[460,80],[400,80]]`, R1 tại `[[580,0],[580,60],[500,60],[500,0]]`, C1 tâm `[660,50]`).

---

## 5. Cách checker kiểm tra (agent phải tự cài đặt đúng như vậy)

Checker dùng **số thực double (IEEE 754)** với sai số **ε = 1e-6 mm**, hình học **vector chính xác** trên đỉnh và bán kính của file JSON gốc. Checker **không** đọc SVG hay ảnh.

### 5.1 Bản sao cứng (xoay + dời, không lật)

Với mảnh có đỉnh đầu vào `P1..Pm`, đỉnh nộp `Q1..Qm` phải cùng số lượng, cùng thứ tự, và tồn tại góc θ cùng vectơ dời T sao cho:

```
Qi = T + Rot(θ) · Pi,   Rot(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]
```

Nếu nghĩ theo "xoay quanh trọng tâm rồi đặt trọng tâm tại C": `Qi = C + Rot(θ)·(Pi − G)`, với G là trọng tâm đa giác đầu vào (công thức dây giày / shoelace).

Phép đối xứng gương hoặc đổi kích thước không có dạng này và **bị từ chối**.

Cách kiểm tra: checker tìm phép xoay + dời **khớp nhất** từ đa giác đầu vào sang các đỉnh nộp (dùng trung bình các đỉnh và phép quay số phức), rồi yêu cầu mọi đỉnh nộp lệch bản khớp **không quá ε = 1e-6 mm**. Mọi kiểm tra tiếp theo (nằm trong vải, khe cắt) đều làm trên **bản khớp**, là bản xoay chính xác của đa giác gốc.

### 5.2 Hình tròn

Chỉ cần nộp tâm. Mảnh được đặt với tâm tại điểm nộp, bán kính lấy từ input.

### 5.3 Nằm trong vải

Toàn bộ hình nằm trong `[−ε, L+ε] × [−ε, W+ε]`.

### 5.4 Khe cắt

Khoảng cách nhỏ nhất giữa hai mảnh bất kỳ `≥ g − ε` (với g = 1 mm), mọi cặp mảnh kể cả cùng bộ.

### 5.5 Bộ

`n` = số giá trị `set_id` khác nhau. Mỗi bộ phải đủ mọi loại mảnh với đúng `quantity`. Thiếu một đỉnh của một mảnh coi như bộ đó không tính (và bộ dở dang làm cả lời giải không hợp lệ).

### 5.6 Giá trị trả về

Checker trả: hợp lệ hay không, `n`, `WA` (mm²), **tỉ lệ sử dụng vải** `= n × A_bộ / (L × W)` (0 đến 1) và danh sách lỗi.

### 5.7 Khuyến nghị in số

In tọa độ với **ít nhất 9 chữ số thập phân** và chừa **biên an toàn lớn hơn ε** (ví dụ đặt khe thực tế 1.000001 hoặc 1.00001 thay vì đúng 1.0).

---

## 6. Dữ liệu huấn luyện

Thư mục có **1000 file** đầu vào `set_000000.json` … `set_000999.json`, đúng định dạng mục 4.1. Các mảnh là **đường viền rập quần thật** (xem `README.md` trong thư mục). Trong các file này:

- Mỗi file có **6–16 loại mảnh** và **8–40 mảnh mỗi bộ**.
- Mỗi đa giác có **52–75 đỉnh**.
- Mỗi mảnh nằm gọn trong hình tròn **đường kính tối đa 583 mm** quanh trọng tâm, nhỏ hơn W, nên **mọi mảnh vừa theo chiều rộng vải ở mọi góc xoay**.
- Bộ test thật (ẩn) có thể dùng **đường viền khác hoặc khoảng giá trị khác**, nên lời giải phải **tổng quát**, không được overfit vào 1000 file train.

---

## 7. Quy định sử dụng dữ liệu và công cụ

**Được phép:**

- Chuyển JSON sang bất kỳ biểu diễn nội bộ nào (SVG, bitmap, lưới ô, đa giác xấp xỉ, thư viện hình học như Shapely) và dùng bất kỳ công thức hình học nào để tìm lời giải.

**Bắt buộc:**

- Output cuối là **JSON tọa độ đỉnh sau cùng** như mục 4.2. Không nộp SVG/ảnh.
- Kết quả chính thức chỉ do checker xác định bằng hình học vector trên đỉnh/bán kính của JSON gốc.
- **Kiểm tra lại bằng hình học vector trước khi nộp.** Bitmap 1 mm/pixel có sai số biên có thể lớn hơn chính khe 1 mm, mà một vi phạm khe là n = 0.
- Hình tròn xấp xỉ bằng đa giác sẽ lệch so với hình tròn thật mà checker dùng. Khi kiểm tra cuối phải dùng hình tròn thật (hoặc xấp xỉ đa giác **bao ngoài** có biên an toàn).

**Không được phép:**

- Nhận diện bộ test (theo tên file, mã băm, kích thước) để trả bố cục dựng sẵn.
- Truy cập mạng khi chạy.
- Lời giải phải **tính bố cục từ dữ liệu đầu vào**.

---

## 8. Quy định từ thể lệ liên quan đến việc dùng AI (quan trọng)

- Được phép dùng công cụ AI hỗ trợ lập trình, **với điều kiện khai báo trung thực** tên công cụ, phạm vi, mục đích sử dụng theo mẫu BTC công bố. Không khai báo hoặc khai báo sai bị trừ đến 30 điểm hoặc truất quyền thi.
- Đội thi phải **hiểu và giải thích được** mã nguồn do AI sinh ra. Nên yêu cầu agent **comment rõ ràng** và viết tài liệu giải thích thuật toán.
- Tuân thủ giấy phép của mã nguồn mở, thư viện được dùng (khai báo MIT, Apache-2.0, GPL…).
- Chung kết: mọi dòng code của sản phẩm phải viết trong 24 giờ thi (9:00 26/12/2026 → 11:00 27/12/2026), repo mới tạo sau khi công bố đề, commit đều (khuyến nghị ≥ mỗi 2 giờ). Mã có sẵn chỉ dùng nếu đã công khai trước ngày khai mạc và khai báo đầy đủ.

> Người dùng nên đối chiếu quy định này với Ban Tổ chức (ityouthunion@iuyouth.edu.vn) trước khi dùng mã sinh sẵn trong 24 giờ thi.

---

## 9. Tiêu chí chấm (theo Thể lệ, tham khảo)

Lưu ý: thể lệ chung mô tả chấm sản phẩm theo thang 100; đề bài này chấm tự động theo WA. Cần hỏi BTC cách kết hợp hai cách chấm.

| Tiêu chí | Điểm |
|---|---|
| Tính sáng tạo | 20 |
| Kỹ thuật & AI (chất lượng mã, kiến trúc, độ khó, phần tự làm) | 25 |
| Tính khả thi & giá trị ứng dụng | 20 |
| Sản phẩm & demo | 15 |
| Thuyết trình & phản biện | 10 |
| AI có trách nhiệm & tuân thủ | 10 |

Hồ sơ nộp: repo (kèm README), slide ≤ 12 trang, video demo ≤ 3 phút. Thuyết trình 5 phút + hỏi đáp 3 phút.

---

## 10. Gợi ý hướng giải (ý kiến tham khảo, không có trong đề)

Đây là bài **2D irregular bin packing / nesting** (NP-khó). Các hướng thực tế:

1. **Tận dụng tính lặp**: mọi bộ giống hệt nhau, nên tối ưu bố cục cho **một bộ** (hoặc một "khối" gồm vài bộ) rồi tịnh tiến/xoay lặp dọc chiều dài 6000 mm. Cân nhắc tổ hợp xen kẽ bộ xoay 180° để các bộ lồng vào nhau.
2. **Chọn góc xoay rời rạc** (ví dụ bước 1°–5°, cộng thêm các góc làm cạnh mảnh song song với trục), vì xoay tự do vô hạn là không gian quá lớn.
3. **Placement heuristics**: bottom-left-fill, sắp mảnh theo diện tích giảm dần, dùng **No-Fit Polygon (NFP)** hoặc **Minkowski sum** để tìm vị trí tiếp xúc (nhớ mở rộng bằng khe 1 mm: offset/buffer đa giác 1 mm hoặc 0.5 mm mỗi bên).
4. **Tối ưu cục bộ / metaheuristic** trên thứ tự mảnh và góc xoay: simulated annealing, genetic algorithm, tìm kiếm cục bộ, kết hợp "overlap minimization".
5. **Tăng n dần**: thử xếp k bộ, nếu được thì thử k+1 (hoặc nén lại để giải phóng chỗ cho bộ mới). Luôn giữ lời giải hợp lệ tốt nhất đã tìm thấy, và **dừng trước 2 phút** (đặt giới hạn an toàn khoảng 100–110 giây, chừa thời gian ghi file).
6. **Lấp chỗ trống**: mảnh nhỏ nằm vào hõm lõm của mảnh lớn (đề cho phép rõ).
7. **Kiểm chứng cuối** bằng checker độc lập: nếu một bộ vi phạm thì loại bỏ bộ đó thay vì nộp lời giải có lỗi.

Thư viện đề xuất: `shapely` (buffer, distance, intersects, affinity.rotate/translate), `numpy`, `scipy`, `pyclipper` (offset/Minkowski), `numba` hoặc C++ cho phần nặng.

---

## 11. Quy trình làm việc đề xuất cho agent

1. Clone dataset: `git clone https://github.com/miqua2308/ITHackathon.git`, đọc `README.md` trong thư mục.
2. Viết `checker.py` theo mục 5, test bằng ví dụ mục 4.3 (n = 1 và n = 2 phải hợp lệ; thử cố tình đặt sai để chắc checker bắt được lỗi).
3. Viết script thống kê diện tích bộ `A_bộ` và cận trên lý thuyết `n_max ≤ floor(L×W / A_bộ)` cho từng file để biết khoảng cách tới tối ưu.
4. Viết baseline đơn giản (xếp lưới / bottom-left) → chạy trên 1000 file → ghi nhận n trung bình, tỉ lệ sử dụng vải, thời gian.
5. Cải tiến thuật toán từng bước; mỗi bước đo lại trên một tập con đại diện (ví dụ 50 file) rồi mới chạy toàn bộ.
6. Đảm bảo không file nào vượt 2 phút và **không file nào bị checker báo lỗi**.
7. Thử nghiệm trên trang demo https://it-hackathon-2026.vercel.app/ để chắc output tương thích checker chính thức.
8. Viết README, comment code, ghi lại phần AI đã hỗ trợ (để khai báo theo mẫu BTC).

---

## 12. Tóm tắt một dòng

> Đọc JSON các mảnh rập → xếp **nhiều bộ đầy đủ nhất** lên vải 6000×1500 mm (xoay tự do, không lật, cách nhau ≥ 1 mm, nằm trong vải) → xuất JSON tọa độ đỉnh. WA nhỏ nhất thắng, hòa thì nhanh hơn thắng; sai một chỗ là n = 0; tối đa 2 phút mỗi test.
