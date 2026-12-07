# IT Hackathon 2026 — Giải Pháp Xếp Sơ Đồ Cắt Vải (2D Irregular Garment Nesting)

Hệ thống giải bài toán **2D Irregular Complete-Set Bin Packing / Marker Making** trên tấm vải chữ nhật kích thước $L \times W$ (mặc định $6000 \times 1500\text{ mm}$), tối đa hóa số bộ sản phẩm hoàn chỉnh $n$ (tối thiểu hóa diện tích vải thừa $WA = L \times W - n \times A_{\text{bộ}}$), đảm bảo tuân thủ 100% ràng buộc hình học cứng (xoay tự do, không lật, nằm hoàn toàn trong vải, khe cắt tối thiểu $g = 1\text{ mm}$, hỗ trợ đa giác lõm lồng vào nhau và hình tròn) trong giới hạn thời gian $\le 2\text{ phút/test}$.

---

## 1. Cấu trúc mã nguồn

```text
hackathon_iu/
├── solve.py                 # CLI chính: python solve.py input.json output.json
├── checker.py               # Bộ kiểm tra độc lập bằng hình học vector IEEE-754 float64
├── visualize.py             # Xuất sơ đồ cắt vải ra SVG (đảo trục Y hướng lên)
├── benchmark.py             # Chạy benchmark song song trên tập con hoặc toàn bộ 1000 file
├── analyze_dataset.py       # Thống kê tập train và tính cận trên lý thuyết n_upper
├── requirements.txt         # Các thư viện phụ thuộc (numpy, shapely, pyclipper)
├── nesting/
│   ├── __init__.py
│   ├── geometry.py          # Chuẩn hóa OBB, bù khe an toàn, phân rã lồi Hertel-Mehlhorn
│   ├── nfp.py               # Tính & cache chính xác NFP (Minkowski sum), truy vấn vùng khả thi
│   └── packer.py            # Bộ tối ưu 3 tầng (Periodic Tiling + Binary Search Global + Jostle)
├── tests/
│   ├── test_checker.py      # Kiểm thử đơn vị cho checker.py (7 test case)
│   └── test_solver.py       # Kiểm thử tích hợp cho solve_instance (4 test case)
├── outputs/                 # Một số file JSON kết quả mẫu đã kiểm chứng
└── results/                 # Kết quả benchmark CSV/JSON và hình SVG minh họa
```

---

## 2. Yêu cầu hệ thống & Cài đặt

- **Python**: Python 3.10+ (đã kiểm thử trên Python 3.12.10, Windows 64-bit).
- **Thư viện mã nguồn mở sử dụng** (tuân thủ đầy đủ giấy phép theo quy định BTC):
  - `numpy` ($\ge 1.26.0$) — Giấy phép **BSD-3-Clause**: tính toán vector/ma trận tọa độ và kiểm tra khoảng cách hình học.
  - `shapely` ($\ge 2.0.0$) — Giấy phép **BSD-3-Clause**: Constrained Delaunay Triangulation, tính diện tích bù $0.5\text{ mm}$, hợp nhất đa giác NFP quy mô lớn.
  - `pyclipper` ($\ge 1.3.0$) — Giấy phép **MIT / BSL-1.0** (Clipper): offset đa giác an toàn, trừ tập hợp đa giác (IFR $\setminus \bigcup \text{NFP}$) tìm vùng đặt khả thi (bao gồm cả các hốc lõm bên trong).

Cài đặt:

```bash
pip install -r requirements.txt
```

---

## 3. Hướng dẫn sử dụng

### Giải một bài toán đơn lẻ

```bash
python solve.py input.json output.json
```

Tùy chọn bổ sung:
- `--time-limit 95`: giới hạn thời gian mềm tính bằng giây (mặc định `95.0`, luôn dừng an toàn trước ngưỡng `120s`).
- `--seed 42`: hạt giống ngẫu nhiên cho pha tinh chỉnh Stage 3.
- `--quiet`: tắt log tóm tắt ra stdout.

### Kiểm tra tính hợp lệ bằng checker độc lập

```bash
python checker.py input.json output.json
```

Trả về JSON gồm `valid`, `n`, `WA`, `utilization`, `A_set`, `errors` và mã thoát `0` nếu hợp lệ (`1` nếu có lỗi).

### Xuất hình ảnh SVG trực quan

```bash
python visualize.py input.json output.json output.svg
```

### Chạy bộ kiểm thử đơn vị & tích hợp (11 test cases)

```bash
python -m unittest discover -s tests -v
```

### Chạy benchmark hàng loạt trên tập dữ liệu huấn luyện

```bash
# Tạo tập dữ liệu (nếu chưa có)
git clone --depth 1 https://github.com/miqua2308/ITHackathon.git data/ITHackathon

# Phân tích cận trên lý thuyết
python analyze_dataset.py

# Benchmark trên 50 file phân tầng
python benchmark.py --subset results/subset_50.json --workers 6 --time-limit 45 --tag subset50

# Benchmark trên toàn bộ 1000 file
python benchmark.py --all --workers 6 --time-limit 45 --tag benchmark_1000
```

---

## 4. Giải thích thuật toán & Đảm bảo toán học

### 4.1 Tiền xử lý hình học (`nesting/geometry.py`)
1. **Chuẩn hóa hệ tọa độ cục bộ & OBB**:
   - Với đa giác: tính trọng tâm diện tích bằng công thức Shoelace (`shoelace_area_and_centroid`), đưa về tọa độ cục bộ $P_{\text{local}} = P - G$.
   - Dùng thuật toán quét cạnh bao lồi (Rotating Calipers) tìm góc xoay chuẩn `base_angle` sao cho Hình chữ nhật bao nhỏ nhất (Oriented Bounding Box — OBB) có trục dài nằm ngang, đồng thời chuẩn hóa hướng $0^\circ$ và $180^\circ$ để các mảnh thuôn dễ lồng ngược chiều vào nhau.
   - Tự động phát hiện đối xứng quay bậc $4$ ($90^\circ$) và bậc $2$ ($180^\circ$) để loại bỏ các góc xoay dư thừa.
2. **Bù khe cắt an toàn (`HALF_GAP = 0.506 mm`)**:
   - Để đảm bảo hai mảnh bất kỳ luôn cách nhau $\ge 1.0\text{ mm}$ dù có sai số làm tròn lưới số nguyên (`SCALE = 1000`, độ phân giải $0.001\text{ mm}$), mỗi mảnh được mở rộng ra ngoài $\ge 0.502\text{ mm}$ bằng `PyclipperOffset(JT_SQUARE)`. Hình tròn bán kính $r$ được bao ngoài bằng đa giác đều 48 cạnh ngoại tiếp bán kính $R_{\text{circum}} = (r + 0.506) / \cos(\pi/48)$.
   - Với các đường cong có nhiều đỉnh lõm nông liên tiếp ($\text{độ sâu} < 0.45\text{ mm}$), hàm `_outward_reflex_bridge` nối cầu **chỉ hướng ra ngoài** (kiểm tra chặt chẽ `contains(orig_poly)` và `exterior.distance >= 0.502 mm`), giúp giảm mạnh số mảnh lồi mà không mất bất kỳ hõm lõm thực sự nào.
3. **Phân rã lồi Hertel-Mehlhorn**:
   - Tam giác hóa đa giác bù bằng `shapely.constrained_delaunay_triangles`, sau đó gộp tham lam các đa giác lồi kề nhau qua đường chéo chung nếu hai góc nối vẫn $\le 180^\circ$.

### 4.2 Tính NFP chính xác & Truy vấn vùng khả thi (`nesting/nfp.py`)
1. **Minkowski Sum tối ưu & Cache đối xứng**:
   - $\text{NFP}(A, B) = A \oplus (-B) = \bigcup_{u,v} (C_{A,u} \oplus (-C_{B,v}))$, trong đó tổng Minkowski giữa hai đa giác lồi CCW tính trong $O(|C_A| + |C_B|)$ bằng phép trộn hai con trỏ theo nửa mặt phẳng góc cạnh.
   - Tận dụng tính chất đối xứng $\text{NFP}(B, A) = -\text{NFP}(A, B)$ giúp giảm một nửa số lần tính toán union.
2. **Inner-Fit Rectangle (IFR) & Vùng khả thi chứa cả lỗ hõm**:
   - Tính $\text{Feasible}(B) = \text{IFR}(B) \setminus \bigcup_k (\text{NFP}(A_k, B) + (x_k, y_k))$ bằng Clipper (`CT_DIFFERENCE`). Vì cả đường biên ngoài và các **lỗ bên trong** của vùng khả thi đều được trích xuất đỉnh ứng viên, mảnh nhỏ có thể tự động chui vào hốc lõm của mảnh lớn.
3. **Kiểm chứng vector tức thời & Cắt tỉa góc xoay**:
   - Áp dụng `best_score_cutoff` để bỏ qua bước `argsort` và kiểm chứng cho các góc có điểm tối thiểu đã kém hơn góc tốt nhất hiện tại.
   - Kiểm chứng lại ứng viên tốt nhất bằng hàm khoảng cách vector chính xác không dùng `np.roll` (`_fast_exact_distance`) với biên an toàn `min_gap = 1.0002 mm`.

### 4.3 Bộ tối ưu 3 tầng theo bộ hoàn chỉnh (`nesting/packer.py`)
1. **Cận trên lý thuyết (`n_upper`)**:
   - Tính $n_{\text{upper}} = \min\left(\lfloor \frac{LW}{A_{\text{bộ}}} \rfloor, \lfloor \frac{(L+1)(W+1)}{A_{\text{buf}}(0.4999)} \rfloor\right)$. Nếu đạt được $n_{\text{upper}}$, dừng ngay lập tức.
2. **Tầng 1 — Xếp khối lấp cột & Tịnh tiến tuần hoàn**:
   - Đóng gói khối $1$ bộ và $k_{\text{col}}$ bộ lấp đầy chiều rộng $W$, tìm bước tịnh tiến cực tiểu $\Delta x$ bằng tìm kiếm nhị phân hình học chính xác, nhân bản dọc chiều dài $L$ và nhồi thêm bộ hoàn chỉnh vào phần dư.
3. **Tầng 2 — Tìm kiếm nhị phân có dự đoán trên toàn bộ tấm vải**:
   - Sắp xếp tất cả mảnh của $k$ bộ theo phân tầng kích thước (mảnh lớn/dài nhất của cả $k$ bộ xếp trước để đan xen $0^\circ / 180^\circ$, mảnh nhỏ/lót túi của cả $k$ bộ lấp đầy các khe trống và hốc lõm sau cùng).
   - Dùng cửa sổ trượt đơn điệu theo từng loại mảnh (`prev_xmin_by_spec`) để giảm số mảnh cắt Clipper từ hàng trăm xuống vài chục mảnh cục bộ.
   - Kết hợp dự đoán tỷ lệ chiều dài `est = floor(k * L / xmax)` và tìm kiếm nhị phân để nhanh chóng hội tụ tới biên $n_{\text{best}}$ và $n_{\text{best}} + 1$.
4. **Tầng 3 — Nén Jostle hai chiều & Tìm kiếm góc mở rộng ở biên**:
   - Trên phương án $k = n_{\text{best}} + 1$ bị tràn nhẹ, chạy nén **Jostle** (ép sát phải tới tường tạm `xmax`, rồi ép sát trái về `0` với cặp góc $0^\circ / 180^\circ$ trong cửa sổ cục bộ).
   - Nếu vẫn sát ngưỡng ($\le 0.48$ bộ hoặc $\le 3.0\%$ chiều dài), mở rộng góc xoay tinh ($\pm 6^\circ$, góc cạnh bao lồi) cho 2 mảnh lớn nhất kèm hoán vị thứ tự loại mảnh. Nếu vượt quá xa ngưỡng khả thi, dừng sớm để tối ưu thời gian chạy cho tiêu chí phân hạng phụ (tie-breaker).

### 4.4 Bộ kiểm tra độc lập (`checker.py`)
- Cài đặt hoàn toàn độc lập bằng đại số vector IEEE-754 `float64`, tách biệt khỏi Shapely/Pyclipper.
- Kiểm tra đủ bộ `set_id` / `quantity`, khớp phép biến hình cứng không đối xứng gương qua tích vô hướng số phức với sai số $\le 10^{-6}\text{ mm}$, kiểm tra nằm trong $[-\varepsilon, L+\varepsilon] \times [-\varepsilon, W+\varepsilon]$ trên **bản khớp**, và kiểm tra khoảng cách Euclid từng cặp $\ge 1 - 10^{-6}\text{ mm}$ qua quét sweep-line.
- `solve.py` luôn gọi `checker.check_solution` lần cuối trước khi ghi file JSON; nếu có bất kỳ sự cố ngoài dự kiến nào sẽ tự động hạ về lời giải hợp lệ trước đó (đảm bảo **0% vi phạm**).

---

## 5. Kết quả thực nghiệm trên 1000 bộ dữ liệu huấn luyện

Đo đạc bằng `python benchmark.py --all --workers 6 --time-limit 45 --tag benchmark_1000` (trên 1000 file `set_000000.json` … `set_000999.json`, nguồn dữ liệu lưu tại `results/benchmark_1000_summary.json`):

| Chỉ số | Kết quả |
|---|---|
| Tổng số file kiểm thử | **1000 / 1000** |
| Số file hợp lệ theo `checker.py` | **1000 / 1000 (100.00%, 0 lỗi)** |
| Số file quá hạn (> 120 giây) | **0 / 1000** |
| Tổng số bộ xếp được (`total_n` / `total_n_upper`) | **17,618 / 22,147 (79.55% cận trên)** |
| Số bộ trung bình mỗi file (`mean_n`) | **17.62** |
| Tổng diện tích vải thừa (`total_WA`) | **2,167,263,585.42 mm²** |
| Diện tích vải thừa trung bình (`mean_WA`) | **2,167,263.59 mm²** |
| Tỉ lệ sử dụng vải trung bình (`mean_utilization`) | **75.92%** |
| Tỉ lệ sử dụng vải trung vị (`median_utilization`) | **75.83%** |
| Tỉ lệ sử dụng vải thấp nhất / cao nhất | **63.69% / 88.12%** |
| Thời gian chạy trung bình / trung vị | **36.07s / 41.53s** |
| Thời gian chạy phân vị P95 / tối đa | **45.55s / 47.18s** |

Kiểm thử đơn vị & tích hợp (`python -m unittest discover -s tests -v`): **11 / 11 test pass**.

---

## 6. Thông tin phục vụ Chung kết & Thể lệ (Mục 8)

### Khai báo sử dụng AI (mẫu tham khảo nộp BTC)
- **Công cụ sử dụng**: Trợ lý lập trình AI (Antigravity / Gemini) hỗ trợ thiết kế kiến trúc module, viết mã nguồn Python (`checker.py`, `nesting/`, `solve.py`, `benchmark.py`, `visualize.py`, `tests/`), tối ưu hóa hiệu năng và viết tài liệu kỹ thuật.
- **Kiểm chứng của đội thi**: Toàn bộ thuật toán hình học (khớp bản sao cứng bằng số phức, công thức Minkowski sum, phân rã lồi Hertel-Mehlhorn, bộ kiểm tra vector độc lập) và kết quả benchmark trên 1000 bộ dữ liệu đều được chạy thực nghiệm, kiểm tra độc lập bằng `checker.py` và trực quan hóa qua `visualize.py`.

### Gợi ý dàn ý Slide (≤ 12 trang) & Video Demo (≤ 3 phút)
1. **Slide 1–2**: Giới thiệu bài toán cắt vải công nghiệp, hàm mục tiêu $WA$ và các ràng buộc cứng ($g = 1\text{ mm}$, không lật, không bộ dở dang).
2. **Slide 3–4**: Thách thức NP-khó & phân tích 1000 bộ dữ liệu mẫu (cận trên lý thuyết $n_{\text{upper}}$).
3. **Slide 5–7**: Kiến trúc 3 tầng (Tiền xử lý & phân rã lồi Hertel-Mehlhorn → NFP chính xác & lỗ khả thi → Tối ưu hóa đa chiến lược Tiling + Global Binary Search + Jostle).
4. **Slide 8–9**: Đảm bảo an toàn 100% (Bù khe $0.506\text{ mm}$, Bridge hướng ngoài, Independent IEEE-754 Vector Checker).
5. **Slide 10–11**: Kết quả thực nghiệm trên 1000 file (`100%` hợp lệ, `75.92%` sử dụng vải, max `88.12%`, max `47.18s < 120s`) kèm hình SVG minh họa trực quan.
6. **Slide 12**: Hướng phát triển & Khai báo AI minh bạch.
7. **Video Demo (≤ 3 phút)**: Quay CLI chạy `solve.py` → `checker.py` → `visualize.py`, mở SVG phóng to khe cắt $1\text{ mm}$ và các mảnh nhỏ lồng trong hốc lõm, hiển thị log tổng kết 1000 file.
