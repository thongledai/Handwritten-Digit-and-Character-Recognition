# Handwritten Digit/Character Recognition

## 1. Giới thiệu đề tài

Đề tài: **Nhận dạng chữ viết tay (Handwritten Digit/Character Recognition)**.

Dự án xây dựng hệ thống nhận dạng chữ số và chữ cái viết tay bằng phương pháp cách sử dụng mạng nơ-ron tích chập (Convolutional Neural Network – CNN).

Hệ thống tiếp nhận hình ảnh chữ viết tay, thực hiện tiền xử lý, trích xuất đặc trưng và phân loại hình ảnh vào các lớp tương ứng.

## 2. Mục tiêu

- Nhận dạng chữ số viết tay từ 0 đến 9.
- Nhận dạng chữ cái tiếng Anh từ A đến Z.

## 3. Dataset

### MNIST Handwritten Digits

- Số lượng hình ảnh: 70.000.
- Tập huấn luyện: 60.000 hình ảnh.
- Tập kiểm thử: 10.000 hình ảnh.
- Kích thước hình ảnh: 28 × 28 pixels.
- Số kênh màu: 1 (Grayscale).
- Số lớp phân loại: 10 (0–9).

Dataset: [MNIST Handwritten Digits](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

### EMNIST Letters

- Số lượng hình ảnh: 145.600.
- Tập huấn luyện: 124.800 hình ảnh.
- Tập kiểm thử: 20.800 hình ảnh.
- Kích thước hình ảnh: 28 × 28 pixels.
- Số kênh màu: 1 (Grayscale).
- Số lớp phân loại: 26 (A–Z).

Dataset: [EMNIST Letters Dataset](https://www.kaggle.com/datasets/crawford/emnist)

## 4. Công nghệ sử dụng

| Công nghệ        | Mục đích                         |
| ---------------- | -------------------------------- |
| Python           | Ngôn ngữ lập trình chính         |
| TensorFlow/Keras | Tải MNIST và quản lý bộ nhớ đệm  |
| PyTorch          | Xây dựng và huấn luyện mô hình   |
| Torchvision      | Tải và xử lý dữ liệu hình ảnh    |
| NumPy            | Tính toán và xử lý dữ liệu       |
| Pandas           | Đọc và xử lý dữ liệu CSV         |
| OpenCV           | Tiền xử lý hình ảnh              |
| Matplotlib       | Trực quan hóa kết quả            |
| Scikit-learn     | Đánh giá mô hình                 |
| KaggleHub        | Tải dataset từ Kaggle            |
| Google Colab     | Môi trường huấn luyện trực tuyến |
| CUDA             | Tăng tốc huấn luyện bằng GPU     |
| Git & GitHub     | Quản lý mã nguồn                 |

## 5. Kiến trúc mô hình

Mô hình CNN dự kiến bao gồm các thành phần chính:

1. **Input Layer:** Tiếp nhận ảnh grayscale kích thước 28 × 28.
2. **Convolutional Layer:** Trích xuất các đặc trưng của hình ảnh.
3. **ReLU Activation:** Tăng tính phi tuyến cho mô hình.
4. **Max Pooling Layer:** Giảm kích thước không gian của feature map.
5. **Flatten Layer:** Chuyển feature map thành vector đặc trưng.
6. **Fully Connected Layer:** Thực hiện phân loại.
7. **Output Layer:** Xuất logits tương ứng với các lớp phân loại.

Số lượng đầu ra của mô hình:

- MNIST: 10 lớp.
- EMNIST Letters: 26 lớp.

## 6. Quy trình thực hiện

1. Thu thập và tải dataset.
2. Khám phá và trực quan hóa dữ liệu.
3. Tiền xử lý và chuẩn hóa hình ảnh.
4. Chuẩn bị tập training, validation và testing.
5. Xây dựng kiến trúc CNN.
6. Huấn luyện mô hình.
7. Đánh giá hiệu suất.
8. Lưu trọng số mô hình.
9. Thử nghiệm nhận dạng hình ảnh thực tế.

## 7. Cấu trúc thư mục hiện tại

```text
.
├── src/
│   ├── __init__.py
│   ├── config.py              # Đường dẫn, kích thước ảnh, nhãn và seed
│   ├── model.py               # Kiến trúc CNN của nhóm
│   ├── data/
│   │   ├── __init__.py
│   │   └── load_dataset.py    # Đọc MNIST, thống kê và chọn mẫu
│   └── utils/
│       ├── __init__.py
│       └── visualization.py   # Vẽ và lưu lưới chữ số
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. Phương pháp đánh giá

Mô hình được đánh giá thông qua các chỉ số:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Training Loss.
- Validation Loss.
- Confusion Matrix.

## 9. Khảo sát MNIST trên Windows

Lệnh khảo sát dùng TensorFlow/Keras để tải MNIST, NumPy để tính thống kê và Matplotlib để vẽ một ảnh cho mỗi chữ số từ 0 đến 9. Mô-đun này chạy độc lập với CNN PyTorch 36 đầu ra trong [src/model.py](src/model.py). Các lệnh dưới đây chỉ khảo sát dữ liệu và không huấn luyện mô hình.

### Thiết lập môi trường

Mở PowerShell tại thư mục gốc của dự án. Nếu đã có `.venv` dùng Python 3.11, bỏ qua bước tạo môi trường.

```powershell
py -3.11 -m venv .venv
```

Nếu Python Launcher không tìm thấy Python 3.11 và bạn đã cài vào thư mục mặc định, dùng lệnh sau để tạo môi trường.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
```

Cài các thư viện trong [requirements.txt](requirements.txt) bằng Python của dự án.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Trong VS Code, mở **Python: Select Interpreter** và chọn `.venv\Scripts\python.exe`. Các lệnh PowerShell ở đây chạy trực tiếp bằng trình thông dịch này nên không cần kích hoạt `Activate.ps1`.

### Tải dữ liệu và tạo ảnh mẫu

```powershell
.\.venv\Scripts\python.exe -m src.data.load_dataset
```

Lần đầu cần Internet để [Keras tải MNIST](https://keras.io/api/datasets/mnist/). Những lần sau Keras dùng lại bản lưu hợp lệ tại `$HOME\.keras\datasets\mnist.npz` theo cấu hình mặc định. Không cần tài khoản Kaggle.

Chương trình in thông tin hai tập ra terminal. Với MNIST gốc, bạn sẽ thấy các giá trị sau.

| Thông tin                            | Giá trị                         |
| ------------------------------------ | ------------------------------- |
| Ảnh và nhãn huấn luyện               | `(60000, 28, 28)` và `(60000,)` |
| Ảnh và nhãn kiểm thử                 | `(10000, 28, 28)` và `(10000,)` |
| Tổng số ảnh                          | 70.000                          |
| Nhãn                                 | 10 lớp từ 0 đến 9               |
| Kiểu dữ liệu và khoảng giá trị pixel | `uint8`, từ 0 đến 255           |
