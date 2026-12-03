# Ứng dụng Điểm danh Sinh viên bằng Nhận dạng Khuôn mặt

Đồ án môn học: **Detection + Recognition** khuôn mặt tự động điểm danh qua Webcam, lưu log SQLite, xuất Excel / Google Sheets và đánh giá thực nghiệm trên tập dữ liệu **LFW (Labeled Faces in the Wild)**.

## 1. Cấu trúc thư mục

- `app.py`: Web server Flask và các API (`/api/register`, `/api/recognize`, `/api/students`, `/api/log`, `/export`, `/api/sync-sheets`).
- `face_engine.py`: Tiền xử lý ảnh bằng **OpenCV** (resize + cân bằng sáng **CLAHE** trên kênh L của không gian màu LAB), phát hiện & trích xuất vector 128 chiều bằng `face_recognition`, xác nhận nhiều frame liên tiếp.
- `database.py`: Quản lý CSDL SQLite (`attendance.db`) theo sinh viên và theo từng buổi học + ngày.
- `sheets_sync.py`: Module mở rộng đồng bộ dữ liệu điểm danh lên Google Sheets.
- `evaluate_lfw.py`: Script đánh giá độ chính xác (Accuracy, Precision, Recall, F1-score, FAR, FRR, ROC AUC, tốc độ xử lý) trên tập LFW và xuất biểu đồ `lfw_evaluation.png`, `lfw_confusion_matrix.png`, `lfw_cases.png`.
- `benchmark_experiments.py`: Script thực nghiệm so sánh Baseline truyền thống (`Haar Cascade + PCA Eigenfaces`) với mô hình gốc và mô hình cải tiến (`Gaussian + CLAHE`), đồng thời kiểm tra độ bền vững (thiếu sáng, nhiễu, mờ, độ phân giải thấp) và xuất `benchmark_robustness.png`.
- `templates/index.html`: Giao diện web (Điểm danh Webcam, Đăng ký & Sinh viên, Nhật ký & Xuất file, Phân tích Pipeline Ảnh & Video với ảnh trung gian từng bước).

## 2. Cài đặt môi trường (Windows)

> **Lưu ý quan trọng:** Máy hiện tại đang dùng Python 3.13 có thể gặp lỗi khi tự biên dịch `dlib`. Khuyên dùng **Python 3.10 hoặc 3.11** (hoặc cài qua `conda` / file `.whl` dựng sẵn).

```powershell
# Khuyến nghị tạo môi trường Python 3.10/3.11 (ví dụ với conda):
conda create -n face_attend python=3.10 -y
conda activate face_attend
conda install -c conda-forge dlib -y
pip install -r requirements.txt
```

Nếu dùng `pip` thuần trên môi trường có sẵn CMake + Visual Studio C++ Build Tools:

```powershell
pip install -r requirements.txt
```

## 3. Chạy Web App điểm danh

```powershell
python app.py
```

Mở trình duyệt tại địa chỉ: `http://127.0.0.1:5000` (lưu ý trình duyệt chỉ cấp quyền webcam trên `localhost` hoặc `HTTPS`).

## 4. Đánh giá mô hình trên tập LFW (đưa số liệu vào báo cáo)

```powershell
python evaluate_lfw.py --max-pairs 200
```

Script sẽ tự động tải tập cặp ảnh LFW test qua `scikit-learn`, in bảng kết quả theo từng ngưỡng (`0.40` → `0.65`) và lưu biểu đồ ROC + phân bố khoảng cách ra file `lfw_evaluation.png`.

## 5. Cấu hình mở rộng Google Sheets (Tùy chọn)

1. Tạo **Service Account** trên Google Cloud Console và bật **Google Sheets API** + **Google Drive API**.
2. Tải file khóa JSON và đổi tên thành `credentials.json` đặt tại thư mục gốc dự án.
3. Tạo một Google Sheet mới và **Share quyền Editor** cho email của Service Account.
4. Vào tab **Nhật ký & Xuất Excel** trên web, nhập tên Google Sheet và nhấn **Đồng bộ lên Google Sheets**.
