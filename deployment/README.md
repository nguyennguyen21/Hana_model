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

## Huấn luyện Transformer hội thoại từ đầu

Language Model Lab hỗ trợ hai luồng Transformer độc lập: next-token text corpus và instruction JSONL.
Instruction API nhận `POST /api/language/transformer/chat/train` với `records` là mảng các object
`{ "instruction": "...", "input": "...", "response": "..." }`; `input` là tùy chọn. Cần ít nhất hai
bản ghi, instruction/response không được rỗng, tổng payload tối đa 5 MiB. Loss chỉ tính trên token
`response` và EOS, còn instruction/input chỉ làm ngữ cảnh. Checkpoint lưu dưới
`models/language/chat/`, report dưới `reports/language/chat/`; không ghi đè checkpoint phân loại hay
Transformer text. Chatbox dùng `POST /api/language/transformer/chat/generate` với `{ "message": "..." }`.

Đây là huấn luyện từ random initialization, không nạp pretrained model. Có API/UI và smoke test kỹ thuật,
nhưng chất lượng trả lời phụ thuộc dữ liệu thật; hiện chưa có corpus hội thoại đã được cung cấp để xác nhận
Hana trả lời tiếng Việt tốt.

### Kho Dataset hội thoại

- `POST /api/language/datasets/upload?filename=<name>.jsonl` nhận JSONL UTF-8 (tối đa 5 MiB).
- Mỗi dòng phải là object `{ "instruction": "...", "input": "...", "response": "..." }`; `input` có thể bỏ.
- Mỗi dòng được kiểm tra nghiêm ngặt. Dòng lỗi làm toàn bộ lần nhập thất bại; bản ghi trùng được phát hiện sau khi chuẩn hóa chữ thường/khoảng trắng và chỉ giữ bản đầu tiên.
- Lưu tách biệt dưới `data/language/instruction/<dataset_id>/`: `source.jsonl` (bản gốc), `records.jsonl` (bản chuẩn hóa) và `metadata.json` (số bản ghi, số trùng, SHA-256 của cả hai tệp, thời gian, preview).
- `GET /api/language/datasets` liệt kê các lần nhập. Mỗi lần nhập tạo `dataset_id` riêng; source và normalized records không bị ghi đè.
- Metadata lưu quality summary: độ dài instruction/response trung bình, min/max, số response ngắn dưới 8 ký tự và số bản ghi có ký tự điều khiển. Đây là cảnh báo để người dùng xem xét, không tự xóa dữ liệu.
- `GET /api/language/datasets/{dataset_id}?q=<text>&offset=0&limit=25` xem trước/tìm kiếm theo instruction, input hoặc response; giới hạn trang tối đa 100. API xác minh SHA-256 của cả `source.jsonl` và `records.jsonl` trước khi trả nội dung.
- Có thể chọn `dataset_id` trong Instruction SFT; API xác minh SHA-256 của cả tệp gốc và bản chuẩn hóa trước khi huấn luyện.
- `GET /api/language/training-history` trả lịch sử các lần SFT thành công. Mỗi dòng trong `data/language/instruction/training_history.jsonl` lưu model/run ID, dataset ID, normalized SHA-256, cấu hình, report và checkpoint. Huấn luyện bằng JSONL dán trực tiếp được ghi nhận với `dataset_id: null`.
- `POST /api/language/datasets/{dataset_id}/records/{index}` nhận `{ "record": {"instruction":"...", "input":"...", "response":"..."}, "approved": true }`; thao tác tạo dataset con mới, tăng `version_number`, lưu `parent_dataset_id`, tính hash mới và giữ nguyên cả thư mục cha lẫn `source.jsonl`. `reviewed_indices` ghi nhận các dòng được người dùng duyệt.
- `POST /api/language/datasets/{dataset_id}/splits` nhận `{ "validation_fraction": 0.2, "seed": 42 }`, tạo manifest bất biến dưới `splits/<split_id>.json`. Nhóm theo instruction + input đã chuẩn hóa để các câu hỏi trùng không rơi vào hai tập khác nhau. `GET .../splits` liệt kê manifest. Gửi thêm `split_id` khi gọi chat/train để pipeline dùng đúng index đã lưu; API kiểm tra dataset hash và manifest SHA-256 trước khi train.
- `GET /api/language/experiments` và `GET /api/language/experiments/compare?run_ids=id1,id2` trả loss cuối, config, dataset/split hash và checkpoint SHA-256 để so sánh. Loss vẫn chỉ là chẩn đoán quá trình tối ưu.
- `POST /api/language/evaluation-sets` nhận `{ "name": "...", "cases": [{"instruction":"...", "input":"...", "expected_response":"..."}] }` (2–500 cases). Bộ kiểm thử được lưu riêng trong `data/language/evaluation/sets/` và đánh dấu `training_eligible: false`; không có đường dẫn để SFT lấy dữ liệu từ đây.
- `POST /api/language/evaluation-sets/{evaluation_set_id}/run` sinh câu trả lời bằng một instruction checkpoint và lưu run/checkpoint hash; exact-match là so khớp chuỗi chuẩn hóa, không phải điểm hiểu ngữ nghĩa. Người dùng chấm từng câu 1–5 và ghi nhận xét qua `POST /api/language/evaluation-runs/{run_id}/ratings`.
- `GET /api/language/evaluation-sets` và `GET /api/language/evaluation-runs` liệt kê test sets và kết quả. Dashboard có editor từng dòng, duyệt, split manifest, so sánh experiment và đánh giá thủ công.
- Cũng có thể tiếp tục gửi `records` trực tiếp như trước. Không được gửi đồng thời `records` và `dataset_id`.
- Dataset hội thoại không dùng chung thư mục `data/processed` và không ghi đè checkpoint phân loại `models/checkpoints/best.json`.

Lưu ý: hiện chưa có nhập nhiều file trong một thao tác, undo/merge nhánh dataset hoặc split test tự động trong Training Split Manager. Split manifest hiện là train/validation; bộ test độc lập được quản lý riêng trong Evaluation Center. Khi không chọn manifest, SFT vẫn dùng split mặc định theo record như trước.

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
