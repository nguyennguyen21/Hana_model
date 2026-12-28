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

Dashboard hiện chỉ còn ba bề mặt: **Dữ liệu đầu vào**, **Theo dõi huấn luyện** và **Hana Chat**. Đưa CSV có
nhãn vào trang Input để Hana kiểm tra, chuẩn bị dataset và tự khởi chạy tabular training với `auto: true`.
Header CSV hiện phải theo schema `f0,f1,...,target`; `target` là số nguyên từ `0` đến `n_classes - 1`.
Không cần tự chọn model hoặc hyperparameter cho luồng CSV tự động.

- `POST /api/datasets/upload?filename=...&n_features=...&n_classes=...&val_size=...&test_size=...`
  nhận raw CSV body, giới hạn 10 MiB và chuẩn bị dataset.
- `POST /api/training/run` với JSON `{ "dataset_id": "...", "auto": true }` được gọi tự động sau khi
  dataset CSV chuẩn bị thành công; Auto Tune chọn tham số theo hardware profile và kích thước dữ liệu.
- Mỗi lần upload dùng `data/workspaces/<dataset_id>/processed`, checkpoint riêng dưới
  `models/experiments/<dataset_id>/` và metrics riêng dưới `reports/experiments/<dataset_id>/`.
  Luồng này không ghi đè `data/processed`, `models/checkpoints/best.json` hoặc checkpoint đang phục vụ.
- Huấn luyện hoàn tất **không tự động thay model đang phục vụ**; đăng ký/activate là thao tác riêng.
- API chỉ cho chạy **một training job tại một thời điểm** để tránh các job ghi đè checkpoint/metrics của nhau.

CSV phải dùng các cột tên chính xác `f0..fN-1` và `target`, mọi feature phải là số. API raw asset kiểm tra
đuôi tệp, chữ ký định dạng cơ bản (magic bytes), UTF-8 và cú pháp JSON/JSONL trước khi lưu; metadata kèm
SHA-256 và trạng thái `recognized_and_staged`/`awaiting_decoder`. Ảnh, text/JSONL, audio và video vẫn được
lưu raw để chờ pipeline chuyên biệt; kiểm tra chữ ký không đồng nghĩa đã giải mã hoặc sẵn sàng huấn luyện.
Không tự động giải mã/huấn luyện những modality này chỉ vì tệp đã upload. Corpus hội thoại còn yêu cầu kiểm duyệt, xác minh license, privacy,
factuality, safety và provenance trước khi export/SFT. Các trang chuyên biệt cũ vẫn được giữ trong code/backend,
nhưng không còn xuất hiện trong điều hướng chính.

Quy trình CSV lưu `quality_report.json` (thống kê trước xử lý) và `quality_assessment.json` trong workspace.
Assessment gắn mã phát hiện cho dữ liệu thiếu, dòng trùng, feature hằng, ngoại lệ IQR và mất cân bằng lớp;
đưa ra khuyến nghị nhưng không tự xóa duplicate, không tự tạo nhãn và không tự cân bằng lớp. Các thao tác
được cấu hình như drop/impute feature hoặc clip IQR được ghi vào `automatic_repairs_performed`. Cảnh báo
không nhất thiết chặn huấn luyện; người dùng cần xem xét các finding có `requires_human_review=true`.

Tự động retry chỉ áp dụng một lần cho phản hồi HTTP 429/503 (lỗi tạm thời có thể xác định). Lỗi dữ liệu,
HTTP 4xx khác và lỗi không rõ trạng thái không được gửi lại mù quáng vì API training hiện chưa có idempotency
key/job lease. Nguyên nhân lỗi gần nhất được hiển thị ở Training Monitor.

### Auto Tune và cấu hình thủ công

- `GET /api/system/hardware` trả `machine_scope=backend_host` (máy chạy Hana API), OS/architecture, CPU model, host/effective logical cores, CPU quota,
  tổng/khả dụng RAM, memory budget, trạng thái container/cgroup, GPU inventory/VRAM và khả năng backend.
  RAM/CPU quota được đọc lại mỗi request; GPU inventory được cache đến khi restart backend. Collector dùng Windows CIM + nvidia-smi, Linux `/proc` + cgroup + DRM sysfs + nvidia-smi, macOS sysctl/vm_stat
  + system_profiler. GPU inventory chỉ là phát hiện phần cứng; `gpu_backend_supported=false` cho build CPU hiện tại.
- Gửi `"auto": true` tới `/api/training/run`, `/api/language/train`,
  `/api/language/transformer/train`, `/api/language/transformer/chat/train` hoặc
  `/api/language/transformer/chat/train-from-export` để chọn preset theo hardware và dataset.
- Các trường cấu hình được gửi kèm vẫn ghi đè giá trị auto; response trả `auto_config` gồm `computed`,
  `selected`, `overrides`, `rationale`, `hardware` và `limitations`.
- Với SFT từ verified export, auto chỉ chọn epochs/learning rate/seed; kiến trúc, tokenizer và base
  checkpoint luôn giữ nguyên theo checkpoint pretraining đã xác minh.
- Auto Tune là heuristic theo phần cứng/giới hạn container và kích thước dữ liệu. Backend hiện chạy CPU đơn luồng;
  phát hiện GPU không đồng nghĩa đã tích hợp CUDA/GPU training. Chưa có benchmark hiệu năng; không diễn giải số core
  thành mức tăng tốc đa luồng.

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

- `POST /api/images/dataset` — body JSON `{ "classes"?: ["circle","square","cross"], "auto"?: true,
  "per_class"?: 24, "image_size"?: 32, "seed"?: 42 }`; mặc định tự chọn số ảnh/class, kích thước ảnh và seed theo
  hardware profile; giá trị gửi tường minh được ghi vào `auto_config.overrides`. Lưu report
  `reports/images/shapes-dataset-auto.json` và PNG tổng hợp dưới `data/raw/images/shapes/<class>/`.
- `POST /api/images/dataset/upload?class=<class>&filename=<name>` — body là bytes ảnh PNG/JPEG/BMP/GIF/WebP
  (tối đa 16 MiB/request). `class` khớp `[a-z0-9_-]{1,32}`; `filename` chỉ là tên tệp (không chứa `/`, `\`),
  extension phải là `.png/.jpg/.jpeg/.bmp`. Ảnh được preflight + decode pixel có giới hạn rồi lưu thành
  `<stem>_<sha256[:12]>.<ext>` trong thư mục class; metadata ghi vào `data/raw/images/shapes/uploads.json`.
  Class cần ít nhất 2 ảnh để chia train/validation; sau khi thêm phải train lại classifier/VAE.
  Ảnh/định dạng/class/tên tệp sai trả `400`, thiếu auth `401`, đang có job ảnh khác trả `409`.
- `GET /api/images/dataset/file?path=<class>/<file>` — xem trước ảnh dataset (PNG/JPEG/BMP/GIF/WebP, tối đa 16 MiB).
- `POST /api/images/classifier/train` — body JSON `{ "data_dir"?: "...", "auto"?: true, "epochs"?: 30, "image_size"?: 16,
  "hidden_size"?: 32, "learning_rate"?: 0.01, "batch_size"?: 16, "l2"?: 0.0001, "val_fraction"?: 0.2,
  "seed"?: 42 }`; mặc định tự tính hyperparameter theo phần cứng + dataset; trường gửi tường minh là override.
  Lưu checkpoint `models/image/shapes-classifier.json` và report `reports/images/shapes-classifier.json`.
- `POST /api/images/classifier/predict` — body `{ "image": "<workspace-relative path>", "top_k"?: 8 }`.
- `POST /api/images/classifier/predict-upload?filename=<name>&top_k=<k>` — body là bytes ảnh PNG/JPEG/BMP/GIF/WebP
  (tối đa 16 MiB/request). Ảnh hợp lệ được lưu tại `data/raw/images/uploads/<stem>_<sha256[:12]>.<ext>`
  (không ghi vào dataset), rồi phân loại bằng checkpoint hiện tại; response gồm `predicted_class`,
  `confidence`, `probabilities` (đã sort và truncate theo `top_k`), `path`, `uploaded_path`,
  `source_filename`, `width`, `height`, `bytes`, `sha256`. Chưa có checkpoint trả `404`; ảnh/định dạng/
  `top_k`/tên tệp sai trả `400`.
- `POST /api/images/vae/train` — body JSON `{ "data_dir"?: "...", "auto"?: true, "epochs"?: 25, "image_size"?: 16,
  "hidden_size"?: 48, "latent_dim"?: 6, "learning_rate"?: 0.01, "beta"?: 0.02, "batch_size"?: 16,
  "val_fraction"?: 0.2, "seed"?: 42 }`; mặc định tự tính hyperparameter theo phần cứng + dataset; lưu
  `models/image/shapes-vae.json` + `reports/images/shapes-vae.json`.
- `POST /api/images/vae/generate` — body JSON `{ "auto"?: true, "samples_per_class"?: 2, "scale"?: 4, "seed"?: 42,
  "classes"?: ["circle"] }`; mặc định tự chọn số mẫu/scale/seed; xóa các file `*.png` cũ trong `reports/images/generated/` rồi sinh PNG mới
  kèm `manifest.json`; response là manifest (items gồm file, sha256, kích thước, mean intensity...).
- `GET /api/images/generated/{file}` — tải PNG đã sinh (chỉ chấp nhận tên `*.png` an toàn).

Các job huấn luyện/sinh ảnh chạy trong `spawn_blocking`, giới hạn một job ảnh tại một thời điểm (trả `409`
nếu bận). Ảnh tải lên được kiểm tra decode bounded PNG/JPEG/BMP/GIF/WebP (ảnh động lấy khung hình đầu); TIFF chưa decode được. Đây là
model ảnh nhỏ thử nghiệm trên ảnh xám (không phải CNN, không pretrained, không text-to-image); chưa có
dataset ảnh thực tế và hệ thống không kiểm duyệt nội dung ảnh tải lên.

Chạy test API (dùng checkpoint giả lập, không cần train):

```powershell
cargo test -p hana-api
```

## Training Control Center và multi-node

### Auto Tune và trang giám sát tập trung

`POST /api/images/classifier/train`, `/api/images/vae/train`, `/api/images/dataset` và `/api/images/vae/generate`
nhận `auto: true` (mặc định bật). Khi không gửi
hyperparameter, API tự quét số class/ảnh trong dataset và tính epochs, image size, hidden/latent size, learning rate,
batch size cùng regularization theo hardware profile. Trường được gửi tường minh vẫn được ưu tiên và ghi nhận trong
`auto_config.overrides`. Auto Tune report được lưu ở `reports/images/shapes-classifier-auto.json` và
`reports/images/shapes-vae-auto.json`, `reports/images/shapes-dataset-auto.json` và
`reports/images/generated-auto.json`; `GET /api/images` trả cấu hình đã lưu cùng preview mới tính và trạng thái job.

Giao diện `Training Control Center` gom CPU/RAM, trạng thái train tabular/image/language, kết quả/checkpoint gần nhất
và lối tắt tới các trang huấn luyện. Đây là bảng giám sát trạng thái/báo cáo, chưa phải telemetry tài nguyên tiến trình
theo thời gian thực hoặc stream loss từng epoch cho tất cả model. Backend hiện CPU đơn luồng, chưa có CUDA/GPU.

### Node Registry và xem trước Scheduler

Training Control Center có thêm khu vực `Node Fleet`. Server lưu node đã đăng ký tại
`data/cluster/nodes.json`, hiển thị hardware profile, trạng thái, heartbeat và tự đánh dấu offline khi quá
30 giây không nhận heartbeat. Các API hiện có:

- `GET /api/cluster/nodes`: danh sách node và trạng thái kết nối.
- `POST /api/cluster/nodes/register`: đăng ký/cập nhật node.
- `POST /api/cluster/nodes/{node_id}/heartbeat`: cập nhật heartbeat, trạng thái và hardware profile.
- `DELETE /api/cluster/nodes/{node_id}`: gỡ node khỏi registry.
- `POST /api/cluster/scheduler/preview`: xem trước node phù hợp theo CPU/RAM/GPU backend.

Đặt `HANA_API_KEY` để bảo vệ các API quản trị và `HANA_NODE_TOKEN` để bật đăng ký/heartbeat; request node
phải gửi `x-hana-node-token` (đồng thời gửi `x-api-key` nếu server bật API key). Không gửi token qua HTTP
không mã hóa trên mạng công cộng: hiện Axum server chưa tự cung cấp TLS, vì vậy cần đặt sau HTTPS reverse
proxy hoặc kênh VPN/TLS đã được quản trị. Không ghi token vào source code hoặc report.

Thao tác `DELETE /api/cluster/nodes/{node_id}` luôn yêu cầu `HANA_API_KEY` được cấu hình và API key hợp lệ;
nếu chưa cấu hình khóa quản trị, endpoint trả `503` thay vì cho phép gỡ node ẩn danh.

**Giới hạn hiện tại:** Node Registry và heartbeat API đã có, Scheduler mới chỉ là `preview_only` và luôn
trả `dispatch_enabled: false`. Chưa có Node Agent cài trên máy worker, job queue/lease, remote execution,
dataset/checkpoint transfer, retry/cancel hoặc phân phối training giữa các máy. Không gửi training job
hoặc dữ liệu sang node khác ở trạng thái này. GPU inventory của node không đồng nghĩa GPU training backend
được hỗ trợ.

### Cài và chạy Node Agent (chỉ đăng ký phần cứng/heartbeat)

Trên mỗi máy worker, lấy cùng phiên bản source/build của Hana và cấu hình biến môi trường sau. `HANA_NODE_ID`
phải duy nhất cho từng máy; `HANA_NODE_TOKEN` phải khớp token trên server; nếu server bật `HANA_API_KEY`
thì agent cũng phải có cùng API key.

```powershell
$env:HANA_SERVER_URL = "https://hana-server.example.com"
$env:HANA_NODE_ID = "worker-laptop-01"
$env:HANA_NODE_NAME = "Laptop Worker 01"
$env:HANA_NODE_TOKEN = "<shared-node-token>"
$env:HANA_API_KEY = "<server-api-key>"
$env:HANA_AGENT_INTERVAL_SECONDS = "10"
cargo run -p hana-api --bin hana-node-agent
```

Agent dùng hardware profiler của chính máy worker, đăng ký một lần và gửi heartbeat/resource profile định kỳ.
Có thể dừng bằng `Ctrl+C`. `HANA_AGENT_INTERVAL_SECONDS` được giới hạn trong khoảng 5–25 giây. HTTP chỉ được
chấp nhận cho `localhost`/loopback để thử nghiệm; địa chỉ server từ xa bắt buộc HTTPS với chứng chỉ hợp lệ.
Agent hiện không nhận hoặc thực thi training job, không đọc/gửi dataset, model hay checkpoint.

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
### Row-level data repair audit

Tabular preprocessing writes `data_repair_report.json` with record/cell findings, a
canonicalized row SHA-256 provenance hash, issue code, recommendation and repair
status. CSV `source_line` is one-based and accounts for the header row; JSON and
Parquet reports retain the one-based data-record index without claiming a physical
source line. The upload API returns only the first 100 diagnostics plus counts.

The original upload is never rewritten. `cleaned_dataset.csv` is a separate
projected/cleaned artifact, and `repair_manifest.json` records source and cleaned
SHA-256 hashes, selected policies and source-record index mapping. Missing labels,
invalid labels and possible duplicates require review; labels are never imputed,
duplicates are never automatically removed, and outliers are only clipped when the
configured outlier policy explicitly selects `clip`. The complete report and
manifest remain in the dataset workspace.

### Tabular training job history and idempotency

`POST /api/training/run` accepts an optional `request_id` (8–96 safe ASCII
characters). The UI sends the same ID for its bounded request attempt. Job records
are persisted under `data/training/jobs/`; repeating a successful request ID returns
the recorded result instead of training twice. A running or failed ID cannot be
reused; an intentional new attempt must use a new ID. The Monitor reads the latest
20 records and displays status, stage, attempt/retry counts and failure class.

Tabular training is currently synchronous and does not expose a safe checkpoint
resume contract. Therefore the API records `retry_count: 0`, does not retry model
execution errors automatically, and reports `resume_supported: false`. Runtime
errors from the training function are classified as unclassified execution failures;
worker join failures are recorded separately. This is durable request/job history,
not yet a persistent background queue or crash-safe training resume system.
