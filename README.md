# Thực hành: Làm sạch, phân tích dữ liệu và mô hình học máy cơ bản bằng Python

Repo này lưu trữ mã nguồn và kết quả bài thực hành quy trình xử lý dữ liệu dạng bảng bằng Python (Pandas, NumPy), kết hợp phân tích khám phá (EDA) và xây dựng mô hình phân loại nhị phân cơ bản (scikit-learn).

> **Lưu ý:** Bộ dữ liệu `du_lieu_mau.csv` là **dữ liệu mô phỏng** được sinh ngẫu nhiên với seed cố định (`2026`) để phục vụ mục đích học tập và thực hành kỹ thuật; không phải dữ liệu kinh doanh thực tế của doanh nghiệp.

## 1. Cấu trúc thư mục

```text
├── tao_du_lieu.py      # Sinh dữ liệu mô phỏng (có chủ ý chèn lỗi để thực hành làm sạch)
├── du_lieu_mau.csv     # Bộ dữ liệu đầu vào (mô phỏng hành vi mua hàng)
├── xu_ly_du_lieu.py    # Quy trình kiểm tra, làm sạch, phân tích và huấn luyện mô hình
├── test_xu_ly.py       # Kiểm thử đơn vị (unit test) cho các hàm xử lý dữ liệu
└── ketqua/             # Thư mục đầu ra được tạo sau khi chạy xu_ly_du_lieu.py
    ├── du_lieu_da_lam_sach.csv
    ├── bieu_do_phan_tich.png
    └── bao_cao_ket_qua.txt
```

## 2. Yêu cầu môi trường và cài đặt

- Python 3.10 trở lên
- Cài đặt các thư viện cần thiết:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## 3. Hướng dẫn chạy

```bash
# 1. (Tùy chọn) Tạo lại file dữ liệu mô phỏng du_lieu_mau.csv
python tao_du_lieu.py

# 2. Chạy quy trình làm sạch, phân tích khám phá và huấn luyện mô hình
python xu_ly_du_lieu.py

# 3. Chạy bộ kiểm thử đơn vị
python -m unittest -v
```

## 4. Nội dung chính của quy trình xử lý

- **Kiểm tra chất lượng dữ liệu:** thống kê kích thước, kiểu dữ liệu, giá trị thiếu, dòng trùng lặp và thống kê mô tả.
- **Làm sạch dữ liệu:** loại bỏ bản ghi trùng lặp, chuẩn hóa định dạng tên khu vực, xử lý ngoại lai theo quy tắc IQR (cắt biên) và điền giá trị thiếu (trung vị cho biến số, giá trị phổ biến nhất cho biến phân loại).
- **Phân tích khám phá (EDA):** tính tỷ lệ mua hàng chung và theo khu vực, đánh giá hệ số tương quan với nhãn `da_mua`, xuất biểu đồ trực quan.
- **Xây dựng và đánh giá mô hình:** mã hóa one-hot biến phân loại, chia tập train/test theo tỷ lệ 80/20 có phân tầng (`stratify`), chuẩn hóa z-score theo tập huấn luyện; huấn luyện và so sánh Hồi quy Logistic và Cây quyết định (`max_depth=4`) với mốc cơ sở (baseline).
- **Kiểm thử đơn vị:** kiểm tra hàm chuẩn hóa chuỗi, xử lý ngoại lai IQR và quy trình làm sạch bằng thư viện `unittest`.