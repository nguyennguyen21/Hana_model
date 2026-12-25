# Triển khai API

`deployment/` là crate Rust `hana-api` dùng Axum + Tokio. API load checkpoint từ biến môi trường
`MODEL_PATH` (mặc định `models/checkpoints/best.json`). Input là ma trận đặc trưng **raw** (chưa scale,
đúng thứ tự `f0..fN`); API tự scale bằng `mean`/`std` lưu trong checkpoint.

## Chạy local

Cần đã train xong để có checkpoint:

```powershell
cargo run --release -p hana-api
```

Biến môi trường tùy chọn:

```powershell
$env:MODEL_PATH = "models/checkpoints/best.json"
$env:BIND_ADDR = "0.0.0.0:8000"
cargo run --release -p hana-api
```

Nếu checkpoint chưa có, server vẫn khởi động nhưng `/health` báo `model_loaded: false` và `/predict`
trả `503`.

Kiểm tra:

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": [[0.1, 0.2, 0.3, 0.4]]}"
```

Response `/predict` gồm `predictions` (nhãn dự đoán) và `probabilities` (xác suất từng lớp). Input sai
(thiếu/sai số đặc trưng, rỗng, quá 256 dòng, không phải số hữu hạn) trả `422` với `{"detail": "..."}`.

## Nhập dữ liệu và huấn luyện từ Dashboard

Mở mục **Input data** trong dashboard để tải lên một file CSV có nhãn (tối đa 10 MiB). Hiện tại luồng
này chỉ hỗ trợ **phân loại dữ liệu bảng số**, với header bắt buộc `f0,f1,...,target`; `target` phải là
số nguyên từ `0` đến `n_classes - 1`. Người dùng nhập số đặc trưng, số lớp và tỷ lệ validation/test.
Hana kiểm tra dữ liệu, tạo split phân tầng và báo cáo chất lượng trước khi cho phép chạy huấn luyện.

- `POST /api/datasets/upload?filename=...&n_features=...&n_classes=...&val_size=...&test_size=...`
  nhận raw CSV body, giới hạn 10 MiB và chuẩn bị dataset.
- `POST /api/training/run` với JSON `{ "dataset_id": "...", "model_kind": "softmax_regression" }`
  huấn luyện trên workspace đã chuẩn bị.
- Mỗi lần upload dùng `data/workspaces/<dataset_id>/processed`, checkpoint riêng dưới
  `models/experiments/<dataset_id>/` và metrics riêng dưới `reports/experiments/<dataset_id>/`.
  Luồng này không ghi đè `data/processed`, `models/checkpoints/best.json` hoặc checkpoint đang phục vụ.
- Huấn luyện hoàn tất **không tự động thay model đang phục vụ**; đăng ký/activate là thao tác riêng.
- API chỉ cho chạy **một training job tại một thời điểm** để tránh các job ghi đè checkpoint/metrics của nhau.

CSV phải dùng các cột tên chính xác `f0..fN-1` và `target`, mọi feature phải là số. Không hỗ trợ
upload ảnh/audio/video, text, dữ liệu chưa gán nhãn hoặc tự suy luận cột nhãn trong trang này. Các
tham số training (epochs, learning rate, batch size, seed và model defaults) lấy từ `configs/train.json`.

Chạy test API (dùng checkpoint giả lập, không cần train):

```powershell
cargo test -p hana-api
```

## Docker

Build từ gốc dự án, sau khi đã có `models/checkpoints/best.json`:

```powershell
docker build -f deployment/Dockerfile -t hana-api .
docker run --rm -p 8000:8000 hana-api
```

Lưu ý: trong môi trường chuyển đổi, Smart App Control chặn chạy `cargo`, nên cả crate `hana-api` lẫn
Dockerfile chưa được biên dịch/build thử; hãy chạy `cargo test -p hana-api` và `docker build ...` trên
máy có toolchain hợp lệ trước khi dùng. Sau lần build Cargo đầu tiên, `Cargo.lock` được sinh ra ở gốc dự
án; nên commit file này để build tái lập được.

## Trước khi lên production

Bản mẫu này chưa có xác thực, rate limit, logging, monitoring, versioning model hay rollback.
Bổ sung các phần đó (hoặc đặt sau API gateway) trước khi phục vụ người dùng thật.
