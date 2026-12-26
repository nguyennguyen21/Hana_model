# Hana — khung dự án xây dựng mô hình AI từ con số 0 (Rust)

Khung thư mục theo cách một dự án AI thực tế vận hành: **dữ liệu đầu vào → tiền xử lý → huấn luyện →
đánh giá → suy luận → triển khai**, kèm cấu hình, kiểm thử và tài liệu. Toàn bộ runtime viết bằng
**Rust**: thư viện `hana`, CLI `hana` (clap) và API Axum trong workspace `deployment`; không còn mã
nguồn Python.

Pipeline mẫu chạy được từ con số 0: phân loại 3 lớp trên 4 đặc trưng bảng, dữ liệu tổng hợp, model
softmax regression dùng `ndarray`. Dữ liệu đầu vào AI được chia theo **loại dữ liệu → ngôn ngữ → chủ đề**.

## 1. Cấu trúc dự án

```text
Hana/
├── Cargo.toml                  # package `hana` + workspace gồm crate `hana-api`
├── Cargo.lock                  # sinh ra sau lần build đầu (nên commit)
├── .gitignore
├── configs/
│   └── train.json              # siêu tham số + đường dẫn (tính từ gốc dự án)
├── data/
│   ├── README.md
│   ├── raw/                    # đầu vào AI, chia theo loại / ngôn ngữ / chủ đề
│   │   ├── README.md           # quy ước chi tiết
│   │   ├── text/<ngôn ngữ>/<chủ đề>/
│   │   ├── image/<ngôn ngữ>/<chủ đề>/
│   │   ├── audio/<ngôn ngữ>/<chủ đề>/
│   │   ├── video/<ngôn ngữ>/<chủ đề>/
│   │   ├── tabular/<ngôn ngữ>/<chủ đề>/
│   │   │   └── none/general/dataset.csv      # (sinh ra) dữ liệu demo
│   │   ├── multimodal/<ngôn ngữ>/<chủ đề>/
│   │   └── other/<ngôn ngữ>/<chủ đề>/
│   ├── interim/                # dữ liệu trung gian
│   ├── processed/              # (sinh ra) train.json, val.json, test.json
│   └── external/               # dữ liệu bên thứ ba
├── notebooks/
│   └── README.md               # khám phá, thử nghiệm (không phải runtime)
├── src/
│   ├── main.rs                 # CLI: dataset, preprocess, train, evaluate, predict, inspect-images
│   ├── lib.rs
│   ├── config.rs               # đọc + kiểm tra config
│   ├── data/
│   │   ├── mod.rs
│   │   ├── make_dataset.rs     # tạo/ingest dữ liệu raw
│   │   ├── preprocess.rs       # validate, chia stratified, scale chỉ trên train
│   │   └── dataset.rs          # lưu/đọc split JSON, scaler
│   ├── models/
│   │   ├── mod.rs
│   │   ├── softmax_regression.rs
│   │   └── checkpoint.rs       # lưu/đọc model + scaler + metadata
│   ├── training/
│   │   ├── mod.rs
│   │   └── train.rs            # mini-batch SGD, chọn checkpoint tốt nhất theo val loss
│   ├── evaluation/
│   │   ├── mod.rs
│   │   └── evaluate.rs         # accuracy, loss, precision/recall/F1, confusion matrix
│   ├── inference/
│   │   ├── mod.rs
│   │   └── predict.rs          # dự đoán từ CSV bằng checkpoint
│   ├── image/
│   │   ├── mod.rs
│   │   └── inspect.rs          # preflight chữ ký, kích thước, giới hạn và SHA-256; chưa decode pixel
│   └── utils/
│       ├── mod.rs
│       └── io.rs
├── tests/
│   └── pipeline.rs             # test validate, split, scale, train, checkpoint, inference
├── models/
│   ├── README.md
│   └── checkpoints/            # (sinh ra) best.json
├── reports/
│   ├── README.md
│   ├── metrics/                # (sinh ra) train_metrics.json, test_metrics.json
│   └── figures/                # biểu đồ
├── deployment/
│   ├── Cargo.toml              # crate `hana-api` (Axum + Tokio)
│   ├── src/lib.rs              # router, handler, validate input
│   ├── src/main.rs             # server (MODEL_PATH, BIND_ADDR)
│   ├── tests/api.rs            # test API bằng checkpoint giả lập
│   ├── Dockerfile
│   └── README.md
└── docs/
    ├── data_card.md
    ├── model_card.md
    └── experiments.md
```

Một số file `.gitkeep` được lược bớt trong sơ đồ.

## 2. Cây dữ liệu đầu vào AI

Mỗi file đầu vào nằm trong đúng một lá:

```text
data/raw/<loại dữ liệu>/<ngôn ngữ>/<chủ đề>/<tên-file>
```

- **Loại dữ liệu (7):** `text`, `image`, `audio`, `video`, `tabular`, `multimodal`, `other`.
- **Ngôn ngữ (5 mặc định):** `vi` (tiếng Việt), `en` (tiếng Anh), `multi` (nhiều ngôn ngữ),
  `none` (không gắn ngôn ngữ: ảnh không chữ, dữ liệu bảng…), `und` (chưa xác định).
  Ngôn ngữ khác dùng mã ISO 639-1 viết thường, ví dụ `ja`, `ko`, `fr`.
- **Chủ đề (8 mặc định):** `general` (tổng hợp), `news` (thời sự), `education` (giáo dục),
  `technology` (công nghệ), `business` (kinh doanh), `entertainment` (giải trí),
  `health` (sức khỏe), `other` (khác).

Cả 7 × 5 × 8 = 280 thư mục lá đã được tạo sẵn. Ví dụ:

```text
data/raw/text/vi/education/bai-giang-01.txt
data/raw/image/none/general/anh-san-pham-001.jpg
data/raw/audio/vi/health/phong-van-bac-si.wav
data/raw/video/en/technology/demo-san-pham.mp4
data/raw/tabular/none/general/dataset.csv        # dữ liệu demo của pipeline
data/raw/multimodal/vi/news/phong-su-so.json
data/raw/other/none/other/cam-bien-3d.bin
```

Thêm ngôn ngữ hoặc chủ đề mới: tạo thư mục cùng cấp với tên viết thường, không dấu, dùng `-` thay
khoảng trắng (ví dụ `khoa-hoc`, `the-thao`, `ja`). Không nhân bản một file vào nhiều lá; nếu file mang
nhiều ngôn ngữ dùng `multi`, nếu chưa rõ dùng `und`. Chi tiết quy ước xem `data/raw/README.md`.

## 3. Chạy thử từ con số 0

Yêu cầu: Rust stable (cài qua <https://rustup.rs>) và linker của hệ điều hành (Windows: MSVC Build
Tools; Linux: `gcc`; macOS: Xcode Command Line Tools). Chạy từ gốc dự án:

```powershell
# 1. Tạo dữ liệu raw tổng hợp vào data/raw/tabular/none/general/dataset.csv
cargo run --release -- make-dataset --config configs/train.json

# 2. Validate, chia stratified, scale chỉ bằng thống kê của train
cargo run --release -- preprocess --config configs/train.json

# 3. Huấn luyện, lưu checkpoint tốt nhất theo validation loss
cargo run --release -- train --config configs/train.json

# 4. Đánh giá trên test set (chỉ chạy sau khi đã chốt model)
cargo run --release -- evaluate --checkpoint models/checkpoints/best.json --split data/processed/test.json --out reports/metrics/test_metrics.json

# 5. Suy luận thử vài dòng đầu (--limit 0 để in tất cả)
cargo run --release -- predict --checkpoint models/checkpoints/best.json --input data/raw/tabular/none/general/dataset.csv --limit 5

# 6. Kiểm tra trước danh sách ảnh, không giải mã pixel; lưu báo cáo JSON
cargo run --release -- inspect-images data/raw/image/none/general/*.jpg --max-files 100 --out reports/image_preflight.json
```

Sau mỗi bước, đầu ra nằm ở:

- `data/processed/train.json`, `val.json`, `test.json` — split đã scale, kèm `mean`/`std` của train.
- `models/checkpoints/best.json` — trọng số, bias, scaler, metadata.
- `reports/metrics/train_metrics.json` — lịch sử train, epoch tốt nhất, val loss/accuracy.
- `reports/metrics/test_metrics.json` — accuracy, loss, precision/recall/F1 theo lớp, confusion matrix.

Kết quả số cụ thể phụ thuộc seed và phiên bản crate; xem file metrics sau khi chạy. Với cấu hình
mặc định (`seed=42`), kết quả tham chiếu khi chạy cùng mã nguồn trên Rust Playground stable
(`rand 0.8.8`, `ndarray 0.17.2`, `csv 1.4.0`) là: split `900/300/300`, epoch tốt nhất `100/100`,
`val_loss=0.016909`, `val_accuracy=1.0`, `test_loss=0.016655`, `test_accuracy=1.0`. Dữ liệu tổng hợp
với seed này khá dễ tách nên đạt 100%; đổi seed hoặc giảm độ tách sẽ cho kết quả khác.

Chạy toàn bộ kiểm thử (pipeline + API, test tự tạo dữ liệu/checkpoint tạm nên không cần train trước):

```powershell
cargo test --workspace
```

Build bản release rồi gọi trực tiếp binary nếu muốn (Windows):

```powershell
cargo build --release
.\target\release\hana.exe preprocess --config configs/train.json
```

## 4. Thay bằng dữ liệu và model thật

**Dữ liệu bảng có nhãn:** có thể dùng mục **Input data** trong Dashboard để tải CSV tối đa 10 MiB,
chọn số đặc trưng/số lớp và tỷ lệ validation/test, kiểm tra chất lượng rồi chuẩn bị split. CSV phải có
các cột số `f0..fN-1` và `target` là nhãn nguyên trong `[0, n_classes)`. Mỗi lần tải lên tạo workspace,
checkpoint và metrics riêng, không ghi đè dữ liệu/checkpoint mặc định. Cũng có thể đặt file vào
`data/raw/<loại>/<ngôn ngữ>/<chủ đề>/`, cập nhật `raw_path` trong `configs/train.json` và chạy CLI.

**Mô hình ngôn ngữ tự huấn luyện:** Hana có neural bigram và decoder-only Transformer nhiều block, đều
khởi tạo trọng số ngẫu nhiên. CLI và API hỗ trợ huấn luyện corpus văn bản; CLI, API và Language Model Lab
cũng hỗ trợ instruction có giám sát (`train-transformer-chat`). Với instruction, loss chỉ áp dụng lên token
câu trả lời của Hana, không áp dụng lên phần câu hỏi. Chatbox trong Language Model Lab gọi checkpoint
instruction riêng. Checkpoint ngôn ngữ được lưu dưới `models/language/`, không dùng Ollama/Qwen/API nhà
cung cấp và không ghi đè `models/checkpoints/best.json`. Xem `docs/FROM_SCRATCH_LANGUAGE_MODEL.md` để
biết định dạng JSONL, lệnh huấn luyện và các giới hạn hiện tại. Đây vẫn là Transformer nhỏ thử nghiệm;
chưa có corpus hội thoại thực tế được cung cấp và chưa thể tuyên bố chatbot đã trả lời tiếng Việt tốt.

Language Model Lab có kho Dataset hội thoại riêng: nhận JSONL UTF-8, kiểm tra từng dòng, loại trùng,
lưu bản gốc + bản chuẩn hóa + metadata SHA-256 theo từng `dataset_id`; dataset đã xác thực có thể
được chọn trực tiếp trong Instruction SFT. Kho nằm tại `data/language/instruction/`, tách khỏi
`data/processed` của pipeline phân loại.

Dataset Manager hội thoại còn cung cấp quality summary (độ dài instruction/response, response ngắn,
ký tự điều khiển), API xem trước/tìm kiếm có phân trang và kiểm tra lại SHA-256 trước khi hiển thị.
Các lần Instruction SFT thành công được ghi vào `data/language/instruction/training_history.jsonl`,
liên kết model/checkpoint với `dataset_id`, normalized SHA-256, cấu hình và report. Smart Data Editor
tạo dataset con khi sửa từng record, lưu `parent_dataset_id` và không ghi đè bản gốc. Training Split
Manager lưu manifest train/validation có seed, gom các câu có instruction/input giống nhau vào cùng
một partition và kiểm tra hash trước khi SFT dùng split. Training Experiment Manager so sánh loss,
cấu hình, dataset/split hash và checkpoint hash. Hana Evaluation Center lưu bộ câu hỏi test riêng,
chạy generation bằng checkpoint đã chọn và cho phép người dùng chấm 1–5/ghi nhận xét. Exact match chỉ
là so khớp chuỗi, không đại diện cho hiểu ngữ nghĩa. Các cảnh báo chất lượng không tự động xóa dữ liệu.

Dữ liệu ảnh/audio/video vẫn cần decoder/loader và mô hình riêng; nhận diện/lưu tệp không đồng nghĩa đã
huấn luyện được các modality đó.

**Model khác:** viết model mới trong `src/models/` (có thể dùng `tch`, `candle`, `burn` cho deep learning),
sửa vòng lặp trong `src/training/train.rs`, và đổi định dạng checkpoint nếu cần. Với model lớn, dùng
`safetensors`/ONNX thay cho JSON; với dữ liệu lớn, dùng Arrow/Parquet thay cho JSON ở `data/processed/`.
Cấu trúc thư mục và quy trình đánh giá giữ nguyên.

**Quy tắc thực tế cần giữ:**

- Không sửa tay `data/raw/`; muốn tái tạo thì chạy lại pipeline.
- Fit scaler/preprocessing **chỉ trên train** rồi áp dụng cho val/test (đã làm trong bản mẫu).
- Không dùng test set để chọn hyperparameter/checkpoint; chỉ dùng val set.
- Không commit dữ liệu thật, checkpoint, báo cáo sinh ra; không để lộ dữ liệu nhạy cảm/PII.
- Logic quan trọng nằm trong `src/` và có test; notebook chỉ để khám phá.
- Mỗi lần đổi dữ liệu/model/hyperparameter: ghi một dòng vào `docs/experiments.md`.

**Image preflight hiện tại:** `inspect-images` nhận diện chữ ký PNG/JPEG/GIF/BMP/WebP/TIFF, đọc kích thước
khi header hỗ trợ, áp dụng giới hạn tệp/kích thước/số pixel/ước lượng bộ nhớ RGBA8 và tính SHA-256 theo
luồng cho ảnh qua kiểm tra. Batch có giới hạn số tệp và cô lập lỗi từng đường dẫn. Đây chỉ là bước kiểm tra
đầu vào: chưa giải mã pixel, chưa đọc/áp dụng EXIF, chưa đánh giá chất lượng ảnh, chưa tạo preview và chưa
thực hiện augmentation hoặc huấn luyện ảnh. `Accepted` không đồng nghĩa ảnh đã được decoder xác thực đầy đủ.

## 5. Triển khai

Xem `deployment/README.md`. API Axum load checkpoint từ `MODEL_PATH` (mặc định
`models/checkpoints/best.json`), validate input, tự scale bằng tham số trong checkpoint và trả về nhãn +
xác suất.

## 6. Giới hạn và trạng thái kiểm chứng

- Đã chạy `cargo test --workspace --no-fail-fast --jobs 1` trên workspace hiện tại: **51 unit tests + 4 pipeline tests + 15 API tests = 70/70 đạt**. API test mở rộng bao gồm tạo dataset con, giữ nguyên bản gốc, duyệt record, tạo và dùng split manifest, ghi experiment/checkpoint hash, tạo evaluation set, chạy đánh giá và lưu điểm người dùng.
- Đã chạy `cargo check --workspace`, `cargo fmt --all -- --check` và `node --check deployment/assets/app.js` thành công.
- Đã chạy smoke test CLI `inspect-images` với PNG mẫu và xuất JSON thành công. Image preflight **chưa phải decoder pixel**; chưa có EXIF, quality analysis, preview hay image training.
- Dashboard có nhập/huấn luyện dữ liệu bảng CSV có nhãn và Language Model Lab cho bigram/Transformer text, kho Dataset hội thoại JSONL có phiên bản và chatbox gọi checkpoint instruction. Chưa có corpus hội thoại thực tế được cung cấp; chất lượng trả lời chưa được xác nhận. Chưa có mô hình huấn luyện ảnh, âm thanh, video và dữ liệu đa phương thức.
- API có xác thực tùy chọn qua `HANA_API_KEY`, access log và request metrics cơ bản; chưa có rate limiting. Docker image chưa được build xác minh trong lượt này.
- Các model hiện hỗ trợ là những mô hình phân loại tabular trong `src/models/`; không nên coi đây là nền tảng deep learning đa phương thức hoàn chỉnh. Dữ liệu mẫu vẫn là dữ liệu tổng hợp; chưa có categorical encoder hoặc probability calibration.
