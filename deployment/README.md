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

CSV phải dùng các cột tên chính xác `f0..fN-1` và `target`, mọi feature phải là số. Trang này không hỗ
trợ upload ảnh/audio/video, text, dữ liệu chưa gán nhãn hoặc tự suy luận cột nhãn. Ảnh có luồng riêng ở
**Image Lab** (tải ảnh theo class vào dataset và dự đoán ảnh tải lên), không dùng cho pipeline phân loại
bảng. Các tham số training (epochs, learning rate, batch size, seed và model defaults) lấy từ
`configs/train.json`.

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

`GET /api/language` trả thêm `conversation_pipeline`: trạng thái SHA-256 của từng corpus, số bản ghi
approved/pending, các cổng license/evidence/privacy/factuality/safety, số lượng train/validation/test
đủ điều kiện và tình trạng Transformer/SFT checkpoint. Đây là báo cáo readiness chỉ đọc, không tự duyệt
dữ liệu và không thay thế bước xác minh trong API export/training.

Luồng production cần dùng `POST /api/language/transformer/train` với `export_id` của corpus đã duyệt,
sau đó `POST /api/language/transformer/chat/train-from-export` với đúng export và base checkpoint có
provenance trùng khớp. Endpoint này chỉ tạo candidate trong trạng thái `candidate_pending_approval`;
không tự cập nhật `models/language/chat/latest.json` và candidate bị từ chối ở API Hana Chat production.
Người kiểm duyệt phải xem held-out test evaluation, xác nhận `used_for_gradient_updates=false`, chạy một
conversation benchmark `test` đủ sáu nhóm, chấm từng case 1–5 và gọi
`POST /api/language/transformer/chat/candidates/{model_id}/promote` với `approve: true`, reviewer và
`benchmark_run_id`. API promotion kiểm tra checkpoint/run/set SHA-256, partition test, test-set lock,
đủ sáu nhóm, nguồn đáp án, rubric và human ratings cùng export manifest/base checkpoint/pretraining task
trước khi ghi approval audit và cập nhật `latest.json`. Benchmark run được gắn vào candidate report và
không cho sửa rating sau promotion. Endpoint `POST /api/language/transformer/chat/train`
cùng dataset JSONL nhập trực tiếp vẫn chỉ là SFT thử nghiệm, gắn `experimental_unverified_direct_sft`
và không đủ điều kiện promote.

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
- `POST /api/language/evaluation-sets` nhận `{ "name": "...", "partition": "validation|test", "cases": [...] }` (2–500 cases). Mỗi case có `category` thuộc `conversation`, `general_knowledge`, `reasoning`, `coding`, `rag_citations`, `multi_turn_memory`; thêm `source_reference` và `scoring_rubric` để truy vết đáp án chuẩn. Partition mặc định là `validation`. Metadata ghi `benchmark_version`, category counts, SHA-256 và `training_eligible: false`; SFT không đọc evaluation sets.
- `POST /api/language/evaluation-sets/{evaluation_set_id}/run` sinh câu trả lời bằng checkpoint đã chọn và lưu checkpoint hash, partition, category summary cùng từng kết quả. Validation có thể chạy lại để phát triển; test partition được khóa bằng thao tác tạo file độc quyền và chỉ cho phép một lần chạy thành công. Nếu tiến trình dừng bất thường trong lúc test, marker được giữ lại theo hướng fail-closed; người quản trị cần kiểm tra thủ công trước khi tạo phiên bản test mới. Exact-match là so khớp chuỗi chuẩn hóa, không phải điểm hiểu ngữ nghĩa. Người dùng chấm từng câu 1–5 và ghi nhận xét qua `POST /api/language/evaluation-runs/{run_id}/ratings`.
- `GET /api/language/evaluation-sets` và `GET /api/language/evaluation-runs` liệt kê các partition và kết quả. Dashboard hiển thị nhóm benchmark, nguồn đáp án, rubric, category summary và đánh giá thủ công. Với `multi_turn_memory`, trường `input` chứa transcript/context hội thoại trước đó; hệ thống chưa tự động chứng minh khả năng ghi nhớ dài hạn.
- Cũng có thể tiếp tục gửi `records` trực tiếp như trước. Không được gửi đồng thời `records` và `dataset_id`.
- Dataset hội thoại không dùng chung thư mục `data/processed` và không ghi đè checkpoint phân loại `models/checkpoints/best.json`.

Lưu ý: hiện chưa có nhập nhiều file trong một thao tác, undo/merge nhánh dataset hoặc split test tự động trong Training Split Manager. Split manifest hiện là train/validation; validation/test benchmark được tạo thành các evaluation set riêng. Người dùng phải giữ test cases kín và chỉ tạo test run sau khi chốt candidate; hệ thống khóa mỗi test set sau lần chạy thành công nhưng không tự xác minh chất lượng nguồn tham chiếu hay ngăn người dùng tạo một test set mới từ cùng nội dung.

## Image Lab API

Image Lab (`GET /api/images`) trả về manifest dataset, metadata/report classifier & VAE, ảnh sinh gần
nhất, defaults, limitations và `dataset.uploads` (ảnh người dùng đã thêm vào dataset). Các endpoint đều
nằm trong middleware xác thực (`x-api-key` hoặc `Authorization: Bearer`); thiếu khóa trả `401`.

- `POST /api/images/dataset` — body JSON `{ "classes"?: ["circle","square","cross"], "per_class"?: 24,
  "image_size"?: 32, "seed"?: 42 }`; tạo PNG tổng hợp dưới `data/raw/images/shapes/<class>/` kèm `manifest.json`.
- `POST /api/images/dataset/upload?class=<class>&filename=<name>` — body là bytes ảnh PNG/JPEG/BMP
  (tối đa 16 MiB/request). `class` khớp `[a-z0-9_-]{1,32}`; `filename` chỉ là tên tệp (không chứa `/`, `\`),
  extension phải là `.png/.jpg/.jpeg/.bmp`. Ảnh được preflight + decode pixel có giới hạn rồi lưu thành
  `<stem>_<sha256[:12]>.<ext>` trong thư mục class; metadata ghi vào `data/raw/images/shapes/uploads.json`.
  Class cần ít nhất 2 ảnh để chia train/validation; sau khi thêm phải train lại classifier/VAE.
  Ảnh/định dạng/class/tên tệp sai trả `400`, thiếu auth `401`, đang có job ảnh khác trả `409`.
- `GET /api/images/dataset/file?path=<class>/<file>` — xem trước ảnh dataset (PNG/JPEG/BMP, tối đa 16 MiB).
- `POST /api/images/classifier/train` — body JSON `{ "data_dir"?: "...", "epochs"?: 30, "image_size"?: 16,
  "hidden_size"?: 32, "learning_rate"?: 0.01, "batch_size"?: 16, "l2"?: 0.0001, "val_fraction"?: 0.2,
  "seed"?: 42 }`; lưu checkpoint `models/image/shapes-classifier.json` và report
  `reports/images/shapes-classifier.json`.
- `POST /api/images/classifier/predict` — body `{ "image": "<workspace-relative path>", "top_k"?: 8 }`.
- `POST /api/images/classifier/predict-upload?filename=<name>&top_k=<k>` — body là bytes ảnh PNG/JPEG/BMP
  (tối đa 16 MiB/request). Ảnh hợp lệ được lưu tại `data/raw/images/uploads/<stem>_<sha256[:12]>.<ext>`
  (không ghi vào dataset), rồi phân loại bằng checkpoint hiện tại; response gồm `predicted_class`,
  `confidence`, `probabilities` (đã sort và truncate theo `top_k`), `path`, `uploaded_path`,
  `source_filename`, `width`, `height`, `bytes`, `sha256`. Chưa có checkpoint trả `404`; ảnh/định dạng/
  `top_k`/tên tệp sai trả `400`.
- `POST /api/images/vae/train` — body JSON `{ "data_dir"?: "...", "epochs"?: 25, "image_size"?: 16,
  "hidden_size"?: 48, "latent_dim"?: 6, "learning_rate"?: 0.01, "beta"?: 0.02, "batch_size"?: 16,
  "val_fraction"?: 0.2, "seed"?: 42 }`; lưu `models/image/shapes-vae.json` + `reports/images/shapes-vae.json`.
- `POST /api/images/vae/generate` — body JSON `{ "samples_per_class"?: 2, "scale"?: 4, "seed"?: 42,
  "classes"?: ["circle"] }`; xóa các file `*.png` cũ trong `reports/images/generated/` rồi sinh PNG mới
  kèm `manifest.json`; response là manifest (items gồm file, sha256, kích thước, mean intensity...).
- `GET /api/images/generated/{file}` — tải PNG đã sinh (chỉ chấp nhận tên `*.png` an toàn).

Các job huấn luyện/sinh ảnh chạy trong `spawn_blocking`, giới hạn một job ảnh tại một thời điểm (trả `409`
nếu bận). Ảnh tải lên được kiểm tra decode bounded PNG/JPEG/BMP; GIF/WebP/TIFF chưa decode được. Đây là
model ảnh nhỏ thử nghiệm trên ảnh xám (không phải CNN, không pretrained, không text-to-image); chưa có
dataset ảnh thực tế và hệ thống không kiểm duyệt nội dung ảnh tải lên.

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

Trạng thái kiểm chứng: `cargo test --workspace` và `cargo check --workspace` đã chạy thành công trên
workspace hiện tại, bao gồm crate `hana-api`. Docker image chưa được build xác minh trong lượt kiểm tra
này. Sau lần build Cargo đầu tiên, `Cargo.lock` được sinh ra ở gốc dự án; nên giữ file này để build tái
lập được.

## Trước khi lên production

Bản mẫu này chưa có xác thực, rate limit, logging, monitoring, versioning model hay rollback.
Bổ sung các phần đó (hoặc đặt sau API gateway) trước khi phục vụ người dùng thật.
