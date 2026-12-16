# TraceTrust AI Service - MobileNetV2 Meat Freshness Inspection

Dịch vụ AI phân tích độ tươi của thịt (Fresh / Half-Fresh / Spoiled) sử dụng mô hình học sâu **MobileNetV2** (PyTorch) và phục vụ qua **FastAPI**.

Dịch vụ này hoạt động độc lập với Spring Boot backend, nhận ảnh qua multipart/form-data từ Spring Boot (thông qua WebClient) và trả về nhãn nhận diện cùng độ tin cậy thực tế (confidence).

---

## 1. Cấu trúc thư mục

```
tracetrust-ai-service/
├── config.py                 # Cấu hình đường dẫn, thiết bị (CPU/GPU), tham số model
├── model.py                  # Kiến trúc mạng MobileNetV2 transfer learning
├── train.py                  # Script huấn luyện và đánh giá mô hình
├── inference.py              # Động cơ suy luận (tiền xử lý ảnh, chạy model, softmax)
├── main.py                   # FastAPI server cung cấp REST API
├── requirements.txt          # Các thư viện Python cần thiết
├── weights/                  # Nơi lưu trọng số tốt nhất (mobilenetv2_meat_best.pth)
└── dataset/                  # Dữ liệu ảnh để train
    ├── train/
    │   ├── FRESH/            # Ảnh thịt tươi dùng để huấn luyện
    │   ├── HALF_FRESH/       # Ảnh thịt ôi vừa / gần hết hạn
    │   └── SPOILED/          # Ảnh thịt hỏng / ôi thiu
    └── val/
        ├── FRESH/            # Ảnh kiểm thử thịt tươi
        ├── HALF_FRESH/       # Ảnh kiểm thử thịt ôi vừa
        └── SPOILED/          # Ảnh kiểm thử thịt hỏng
```

---

## 2. Hướng dẫn cài đặt môi trường

### Bước 2.1: Tạo Virtual Environment (Khuyến nghị Python 3.10 hoặc 3.11)
```bash
# Di chuyển vào thư mục dịch vụ AI
cd d:/tracetrust-project/tracetrust-ai-service

# Tạo virtualenv
python -m venv venv

# Kích hoạt môi trường (Windows PowerShell)
.\venv\Scripts\Activate.ps1
# Hoặc trên Command Prompt (cmd)
.\venv\Scripts\activate.bat
```

### Bước 2.2: Cài đặt thư viện
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Nếu máy tính có card đồ họa NVIDIA CUDA, bạn có thể cài bản PyTorch CUDA từ [pytorch.org](https://pytorch.org/) để huấn luyện nhanh hơn)*.

---

## 3. Hướng dẫn chuẩn bị hình ảnh để Train (Gắn ảnh vào mô hình)

Để mô hình học nhận diện chuẩn xác, bạn cần thu thập ảnh và phân loại vào các thư mục theo cấu trúc chuẩn `ImageFolder`:

### Quy tắc phân loại thư mục:
- **`dataset/train/FRESH/`**: Ảnh các thớ thịt có màu đỏ hồng tươi tắn, bề mặt khô ráo, mỡ trắng hoặc ngà sáng tự nhiên.
- **`dataset/train/HALF_FRESH/`**: Ảnh thịt màu bắt đầu sẫm, hơi tái hoặc chảy nước nhẹ, giảm độ đàn hồi.
- **`dataset/train/SPOILED/`**: Ảnh thịt chuyển màu xám nâu/thâm đen, có nhớt, mốc hoặc có dấu hiệu biến chất.
- Tương tự với thư mục `dataset/val/` (Dành cho việc kiểm tra độ chính xác sau mỗi epoch, thông thường chia tỉ lệ **80% train - 20% val**).

### Số lượng ảnh khuyến nghị:
- **Tối thiểu:** 30 - 50 ảnh cho mỗi nhãn (class) để mô hình hội tụ cơ bản nhờ transfer learning.
- **Lý tưởng:** 200 - 500 ảnh/nhãn để đạt độ chính xác > 92% trong các góc chụp và ánh sáng khác nhau.
- Định dạng: `.jpg`, `.jpeg`, `.png`, kích thước bất kỳ (mô hình sẽ tự động crop và resize về 224x224).

---

## 4. Lệnh chạy Huấn luyện (Train)

Sau khi đã copy ảnh vào các thư mục trên, chạy lệnh:

```bash
# Chạy với tham số mặc định (20 epochs, batch size 16)
python train.py

# Hoặc tùy biến tham số
python train.py --epochs 25 --batch_size 16 --lr 0.0003 --device cuda
```

### Quá trình huấn luyện:
- Script sẽ tự động áp dụng **Data Augmentation** (lật ngang, xoay góc nhẹ, đổi độ sáng tương phản) nhằm tăng độ bền vững trước điều kiện chụp ảnh mobile.
- Mô hình lưu danh sách nhãn vào `weights/classes.json`.
- Sau mỗi epoch, nếu Validation Accuracy tăng lên, mô hình sẽ tự động lưu lại phiên bản tốt nhất vào:
  👉 `weights/mobilenetv2_meat_best.pth`

---

## 5. Khởi chạy FastAPI Server

Sau khi đã có model weights (hoặc thậm chí trước khi train, hệ thống sẽ tự động dùng chế độ warmup pretrained):

```bash
# Chạy trực tiếp qua python
python main.py

# Hoặc qua uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

- API Server: `http://localhost:8000`
- Swagger UI tài liệu tương tác: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

---

## 6. Kiểm tra API Dự đoán (Prediction Contract)

### Test bằng cURL:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@duong_dan_toi_anh_thit.jpg"
```

### JSON Response trả về:
```json
{
  "success": true,
  "label": "FRESH",
  "confidence": 0.9654,
  "model_version": "mobilenetv2_meat_v1.0",
  "is_acceptable": true,
  "all_scores": {
    "FRESH": 0.9654,
    "HALF_FRESH": 0.0245,
    "SPOILED": 0.0101
  },
  "inference_time_ms": 28.4,
  "weights_mode": "trained"
}
```
Spring Boot WebClient sẽ gọi endpoint này và lưu toàn bộ thông tin trên vào PostgreSQL!
