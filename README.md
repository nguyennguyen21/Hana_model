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
│   ├── main.rs                 # CLI: dataset, preprocess, train, evaluate, predict, inspect-images, image-* (Image Lab)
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
│   │   ├── decode.rs           # decoder pixel PNG/JPEG/BMP/GIF/WebP có giới hạn byte/kích thước/số pixel
│   │   ├── synthetic.rs        # sinh dataset PNG tổng hợp circle/square/cross + manifest.json
│   │   ├── dataset.rs          # nạp dataset, RGB 3 kênh cho classifier và grayscale cho VAE
│   │   ├── optim.rs            # Adam + RNG có seed cho MLP/VAE viết từ đầu
│   │   ├── classifier.rs       # MLP 1 lớp ẩn phân loại ảnh RGB, tương thích checkpoint grayscale cũ
│   │   ├── vae.rs              # class-conditional VAE nhỏ (MLP encoder/decoder), checkpoint/report
│   │   ├── generate.rs         # sinh PNG từ latent N(0, I), phóng nearest-neighbor, manifest
│   │   └── inspect.rs          # preflight chữ ký, kích thước, giới hạn và SHA-256; chưa decode pixel
│   └── utils/
│       ├── mod.rs
│       └── io.rs
├── tests/
│   ├── pipeline.rs             # test validate, split, scale, train, checkpoint, inference
│   └── image.rs                # test decode giới hạn, classifier, checkpoint reload, VAE sinh PNG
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
- **Chủ đề (12 mặc định):** `general` (tổng hợp), `news` (thời sự), `education` (giáo dục),
  `technology` (công nghệ), `science_engineering` (khoa học và kỹ thuật),
  `mathematics` (toán học), `business` (kinh doanh), `law_society` (pháp luật và xã hội),
  `health` (sức khỏe), `communication_creativity` (giao tiếp và sáng tạo),
  `entertainment` (giải trí), `other` (khác).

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

### Image Lab — dataset ảnh, classifier và VAE từ đầu

Hana có pipeline ảnh nhỏ viết hoàn toàn bằng Rust (decode pixel PNG/JPEG/BMP/GIF/WebP có giới hạn; GIF/WebP động lấy khung hình đầu). Classifier
đọc ảnh màu RGB đủ 3 kênh ở 8–64 px, không loại bỏ thông tin màu và không dùng pretrained weights.
VAE sinh ảnh hiện vẫn dùng grayscale. Dataset mặc định là ảnh hình học tổng hợp; có thể thêm ảnh
người dùng qua API/dashboard (PNG/JPEG/BMP/GIF/WebP, tối đa 16 MiB mỗi ảnh khi upload).

```powershell
# 1. Tạo dataset PNG tổng hợp: data/raw/images/shapes/<class>/<index>.png + manifest.json
cargo run --release -- image-make-dataset --out data/raw/images/shapes --classes circle,square,cross --per-class 40 --image-size 32 --seed 42

# 2. Huấn luyện classifier MLP một lớp ẩn trên ảnh RGB 16x16 (mặc định 30 epoch)
cargo run --release -- image-train --data-dir data/raw/images/shapes --checkpoint models/image/shapes-classifier.json --report reports/images/shapes-classifier.json --epochs 30 --image-size 16 --hidden-size 32 --learning-rate 0.01 --batch-size 16 --l2 0.0001 --val-fraction 0.2 --seed 42

# 3. Dự đoán một ảnh bất kỳ (PNG/JPEG/BMP/GIF/WebP)
cargo run --release -- image-predict --checkpoint models/image/shapes-classifier.json --image data/raw/images/shapes/circle/0000.png --top-k 3

# 4. Huấn luyện class-conditional VAE nhỏ (latent mặc định 6, beta 0.02, 25 epoch)
cargo run --release -- image-vae-train --data-dir data/raw/images/shapes --checkpoint models/image/shapes-vae.json --report reports/images/shapes-vae.json --epochs 25 --image-size 16 --hidden-size 48 --latent-dim 6 --learning-rate 0.01 --beta 0.02 --batch-size 16 --val-fraction 0.2 --seed 42

# 5. Sinh ảnh PNG (mặc định 2 mẫu/class, phóng nearest-neighbor x4) + manifest
cargo run --release -- image-generate --checkpoint models/image/shapes-vae.json --out-dir reports/images/generated --samples-per-class 2 --scale 4 --seed 42
```

Dashboard **Image Lab** và API `/api/images*` cho phép tạo dataset tổng hợp, **tải ảnh của bạn lên
dataset theo class** (`POST /api/images/dataset/upload`) rồi huấn luyện lại, và **dự đoán ảnh tải lên**
(`POST /api/images/classifier/predict-upload`) mà không cần đặt ảnh vào thư mục dataset. Ảnh tải lên
được kiểm tra preflight + decode pixel có giới hạn trước khi lưu; ảnh dùng để dự đoán nằm riêng tại
`data/raw/images/uploads/`, ảnh thêm vào dataset nằm tại `data/raw/images/shapes/<class>/` và được ghi
vào `uploads.json`. Đây là model nhỏ thử nghiệm: ảnh sinh ra ở độ phân giải thấp, thường mờ/đơn giản,
không phải text-to-image hay photo generator; chưa có dataset ảnh thực tế và chưa chứng minh khả năng
tổng quát hóa ngoài ảnh tổng hợp.

## 4. Thay bằng dữ liệu và model thật

**Dữ liệu bảng có nhãn:** có thể dùng mục **Input data** trong Dashboard để tải CSV tối đa 10 MiB,
chọn số đặc trưng/số lớp và tỷ lệ validation/test, kiểm tra chất lượng rồi chuẩn bị split. CSV phải có
các cột số `f0..fN-1` và `target` là nhãn nguyên trong `[0, n_classes)`. Mỗi lần tải lên tạo workspace,
checkpoint và metrics riêng, không ghi đè dữ liệu/checkpoint mặc định. Cũng có thể đặt file vào
`data/raw/<loại>/<ngôn ngữ>/<chủ đề>/`, cập nhật `raw_path` trong `configs/train.json` và chạy CLI.

**Mô hình ngôn ngữ tự huấn luyện:** Hana có neural bigram và decoder-only Transformer nhiều block, đều
khởi tạo trọng số ngẫu nhiên. CLI và API hỗ trợ huấn luyện corpus văn bản; CLI, API và Language Model Lab
cũng hỗ trợ instruction có giám sát (`train-transformer-chat`). Với instruction, loss chỉ áp dụng lên token
câu trả lời của Hana, không áp dụng lên phần câu hỏi. Instruction SFT (train/resume/fine-tune) dùng
sequence-level training — một lượt forward/backward cho cả câu thay vì từng token (~40× nhanh hơn ở
cấu hình đã đo) — và mặc định **chọn snapshot theo validation loss tốt nhất kèm early stopping**
(patience 6 ở API; CLI có `--early-stopping-patience` / `--select-best-validation-checkpoint`), report
ghi thêm `best_epoch`/`best_validation_loss`/`stopped_early`. Checkpoint ngôn ngữ được lưu dưới
`models/language/`, không dùng Ollama/Qwen/API nhà cung cấp và không ghi đè
`models/checkpoints/best.json`. Xem `docs/FROM_SCRATCH_LANGUAGE_MODEL.md` để biết định dạng JSONL,
lệnh huấn luyện và các giới hạn hiện tại.

**Trạng thái chat thử nghiệm hiện tại:** checkpoint experimental mới nhất (xem
`data/language/instruction/training_history.jsonl` để lấy id hiện hành; tại thời điểm cập nhật là
`hana-chat-1798735378-2`, 374.352 tham số, dataset `hana-direct-sft-v15.jsonl` 4.166 records gồm
seed sạch đã rút gọn đáp án và nhân đôi (replay) + biến thể bề mặt (case/dấu câu/đại từ/từ đệm) +
hội thoại hằng ngày mới (giờ giấc/cảm xúc/sở thích/ngôn ngữ/học tập) + câu ngoài phạm vi có abstention
response + 500 passage-recall và 1.066 câu hỏi định nghĩa `<chủ đề> là gì?` từ kho Wikipedia
(trong đó định nghĩa của 31 chủ đề gốc được nhân mẫu thêm 5 bản sao), best epoch 14 (best val 1.307),
test loss 3.196 trên 130 records held-out. Checkpoint này được người dùng chỉ định promote làm mặc
định (UI: `PINNED_MODEL_ID`) dù cổng kiểm duyệt FAIL duy nhất ở test loss tổng (3.196 > 3.125 của
model trước, golden 24/30 và OOD 10/10 đều đạt) — xem `docs/experiments.md` E013-E023. Endpoint
preview sinh 3 ứng viên (seed tăng dần, temperature giảm nhẹ) và chọn bản sạch nhất theo điểm
(trọn câu, không lặp, không token rác) — tự nhất quán giúp nhiều câu định nghĩa (`Kinh tế là gì?`,
`Ngôn ngữ học là gì`, `Y học là gì`) trả lời trọn vẹn ngay trong cùng tin nhắn; chế độ đa đoạn vẫn
dùng retry-tối-đa-2-lần khi rơi vào fallback/cụt câu như trước.
Endpoint preview cho phép kết nối checkpoint này vào Hana Chat thử nghiệm với temperature 0.6 và
trần 80 token mới (đã đo trên golden set: 0.55–0.65 cho tỷ lệ đạt cao nhất, xem E013); vì
checkpoint chỉ được huấn luyện trên lượt hội thoại đơn lẻ, client chỉ gửi tin nhắn hiện tại (không kèm
lịch sử), và phía server tự tách tin nhắn chứa nhiều câu hỏi ngăn bởi dấu phẩy/chấm phẩy thành từng
đoạn để trả lời riêng rồi ghép lại (khử các đoạn/biến thể gần trùng nhau trước khi sinh). Endpoint preview còn có **intent gate**: phân loại tin nhắn bằng Dice similarity trên token
đã gập dấu với instruction trong dataset đã train — nếu câu gần nhất là ví dụ abstention hoặc điểm
thấp hơn ngưỡng 0.5 thì từ chối rõ ràng thay vì sinh văn bản bịa (đã kiểm chứng: 7/8 câu hỏi lạ
held-out bị từ chối; còn một ca lọt do giống gần với câu đã-train). Kho dữ liệu lớn hơn, gồm 701 bài
tiếng Việt tải từ vi.wikipedia.org (`data/raw/text/vi/wikipedia_vi_expanded_20261229.jsonl`, kèm
title/URL/revision/CC-BY-SA), đã được thử ở dataset v6 nhưng làm loãng phần hội thoại cốt lõi khi
train tại trần 5M step mặc định nên chưa dùng làm mặc định — xem `docs/experiments.md`
E002-E021. Đây vẫn là Transformer nhỏ thử nghiệm: trả lời đúng một số câu đơn giản trong phạm vi đã
huấn luyện; chưa thể tuyên bố chatbot đã trả lời tiếng Việt tốt và chưa có checkpoint production.

**Ổn định sinh văn bản:** UI thử nghiệm gửi temperature 0.6 (điểm cao nhất khi quét 0.2–0.8 trên
golden set ở seed cố định 42) và tối đa 80 token mới. Sampler giữ phạt lặp mềm + top-k 16 như cũ —
các biến thể phạt mạnh hơn/chặn cứng n-gram đã được đo là phá các cụm hợp lệ lặp tự nhiên trong đáp
án chuẩn (`huấn luyện`, `tiếng Việt`) nên đã gỡ bỏ; chống lặp từ nằm ở guardrail hậu xử lý của
endpoint preview: giữ tối đa 2 câu đầu và dừng trước câu đầu tiên chứa từ lặp kề nhau (triệu chứng
`toàn toàn`/`máy máy`), rơi về câu dự phòng chỉ khi ngay câu đầu đã lặp.
Đầu vào được chuẩn hoá gộp khoảng trắng trước khi vào gate và prompt (template huấn luyện/suy luận
là một định dạng duy nhất `Người dùng: …\nHana:`; tokenizer NFC hoá tiếng Việt khi encode).

**Vòng lặp tự học có kiểm soát (không tự học từ output thô của model):** câu hỏi bị intent gate từ
chối được ghi vào `data/pending_questions.jsonl`; `tools/process_pending_questions.py` gom cụm theo
Dice similarity và tách thành `data/reject_pool.jsonl` (ngoài phạm vi → ghép câu từ chối chuẩn để
train) và `data/pending_review.jsonl` (trong phạm vi nhưng chưa có nhãn chắc chắn → chờ người duyệt,
không tự đưa vào train). `tools/augment_questions.py` sinh biến thể câu hỏi có kiểm soát (case, dấu
câu, từ đệm, đại từ bạn/cậu) từ tập sạch `data/seed_sft.jsonl` thành `data/synthetic_aug.jsonl`,
luôn ghép với câu trả lời chuẩn đã duyệt của câu gốc — tuyệt đối không dùng văn bản model sinh ra
làm dữ liệu train (chống model collapse). Khi retrain, dữ liệu gốc luôn được trộn lại toàn bộ
(replay) cùng synthetic/reject mới.

**Cổng kiểm duyệt tự động trước khi promote:** `tools/eval_gate.py` so checkpoint ứng viên với
champion hiện tại trên ba điều kiện: test loss tổng trên tập held-out không cao hơn, tỷ lệ đạt bộ
câu chuẩn `eval/golden_test.jsonl` không thấp hơn, và tỷ lệ từ chối đúng câu ngoài phạm vi đạt
≥85% — thiếu một điều kiện là FAIL và giữ nguyên champion. Lượt ứng viên trên seed+synthetic+reject
(E010) đạt golden 17/30 cao hơn champion 15/30 và từ chối OOD 10/10 nhưng test loss tổng 5.044 cao
hơn champion 4.194 (nặng ở nhóm grounded) nên bị cổng từ chối promote; champion được khôi phục ở
E011. Test loss từng nhóm (grounded/paraphrase/OOD) đo bằng CLI `evaluate-transformer-chat`.

**Nâng cấp hạ tầng đã triển khai:** đánh giá loss mỗi epoch (train/validation) được song song hoá bằng
rayon (`mean_sequence_loss`/`mean_transformer_loss`), gỡ nút thắt đơn luồng còn lại sau sequence
training. Transformer hỗ trợ **RoPE tuỳ chọn** (`use_rope`, mặc định tắt để tương thích checkpoint cũ;
CLI `--use-rope`, fine-tune từ pretrained bắt buộc khớp cờ này; đã kiểm chứng bằng finite-difference).
Checkpoint Transformer lưu thêm được dạng **safetensors** (`save_safetensors`/`load_safetensors`,
`load()` tự nhận diện đuôi `.safetensors`, CLI `convert-checkpoint` chuyển đổi hai chiều) — trên
champion hiện hành: 31,5 MB JSON → 9,1 MB safetensors và bit-exact sau khi bật feature
`float_roundtrip` cho serde_json (trước đó JSON parse lệch tối đa 1 ulp so với giá trị gốc).
Dữ liệu bảng đã xử lý được ghi thêm **bản sao Parquet** cạnh JSON trong `save_split`
(cột `f0..f{n-1}` Float64 + `target` Int64, scaler trong metadata file, đọc lại bằng
`load_split_parquet`; JSON vẫn là định dạng canonical mà các loader cũ đọc). Image classifier có
augmentation tuỳ chọn (flip ngang + jitter độ sáng, chỉ khi train; CLI `--augment`, API bật mặc định).
Chưa làm trong lượt này, có chủ đích: chuyển lõi sang candle/burn-GPU (viết lại autograd toàn bộ,
phá định dạng checkpoint/optimizer hiện tại — cần dự án riêng), RMSNorm (đổi layout tham số, cần
migration checkpoint), CNN thay MLP và EXIF orientation cho Image Lab, hoàn thiện remote worker
gRPC/WebSocket (khung Node Registry/heartbeat đã có) và decoder audio/video (symphonia) — xem
`docs/experiments.md` E012.

Language Model Lab có kho Dataset hội thoại riêng: nhận JSONL UTF-8, kiểm tra từng dòng, loại trùng,
lưu bản gốc + bản chuẩn hóa + metadata SHA-256 theo từng `dataset_id`; dataset đã xác thực có thể
được chọn trực tiếp trong Instruction SFT. Kho nằm tại `data/language/instruction/`, tách khỏi
`data/processed` của pipeline phân loại.

Đường SFT dùng JSONL/dataset nhập trực tiếp chỉ dành cho thử nghiệm: checkpoint được đánh dấu
`experimental_unverified_direct_sft`, không cập nhật production `latest.json` và không thể được Hana
Chat chính thức nạp. SFT từ corpus export đã xác minh cũng chỉ tạo candidate `candidate_pending_approval`;
candidate không được Chat sử dụng cho đến khi người kiểm duyệt xem held-out test evaluation, chạy một
conversation benchmark test đủ sáu nhóm, chấm mọi case và gọi API promotion với `benchmark_run_id`.
Promotion kiểm tra SHA-256 của candidate, benchmark run/test set, nguồn đáp án, rubric, human ratings,
export manifest và base pretraining provenance. Test set chỉ cho phép một lần chạy thành công; benchmark
được gắn vào approval audit và không cho sửa rating sau promotion. Chỉ candidate qua cả hai lớp kiểm tra
mới được ghi vào production `latest.json`.

Dataset Manager hội thoại còn cung cấp quality summary (độ dài instruction/response, response ngắn,
ký tự điều khiển), API xem trước/tìm kiếm có phân trang và kiểm tra lại SHA-256 trước khi hiển thị.
Các lần Instruction SFT thành công được ghi vào `data/language/instruction/training_history.jsonl`,
liên kết model/checkpoint với `dataset_id`, normalized SHA-256, cấu hình và report. Smart Data Editor
tạo dataset con khi sửa từng record, lưu `parent_dataset_id` và không ghi đè bản gốc. Training Split
Manager lưu manifest train/validation có seed, gom các câu có instruction/input giống nhau vào cùng
một partition và kiểm tra hash trước khi SFT dùng split. Training Experiment Manager so sánh loss,
cấu hình, dataset/split hash và checkpoint hash. Hana Evaluation Center phân biệt validation/test,
phân loại sáu nhóm hội thoại, kiến thức, suy luận, lập trình, RAG/citation và multi-turn/memory; mỗi case
có thể lưu nguồn đáp án và rubric. Validation được chạy lại để phát triển; test set bị khóa sau một lần
chạy thành công. Exact match chỉ là so khớp chuỗi, không đại diện cho hiểu ngữ nghĩa; grounding hiện tại
vẫn dựa trên retrieval/citation/heuristic và cần người đánh giá nội dung. Các cảnh báo chất lượng không
tự động xóa dữ liệu.

**Hardware Profiler & Auto Tune:** API `/api/system/hardware` nhận diện CPU, số luồng host/hiệu lực,
RAM tổng/khả dụng, giới hạn cgroup/container và danh sách GPU/VRAM khi hệ điều hành cung cấp thông tin.
Profile đại diện cho máy chạy Hana API (không phải máy mở trình duyệt); mỗi máy cài/chạy một Hana instance sẽ
tự phát hiện cấu hình riêng. Node Registry, Node Agent đăng ký/heartbeat và scheduler preview đã có ở mức nền tảng;
điều phối job huấn luyện từ xa thực sự vẫn chưa được triển khai.
Có collector riêng cho Windows, Linux và macOS; GPU inventory được cache trong vòng đời tiến trình,
RAM/CPU quota được đọc lại theo request. Mỗi instance Hana tự lập profile trên máy đang chạy, không dùng
cấu hình cố định từ máy phát triển. Auto Tune có preset theo dataset/model cho tabular, bigram,
Transformer pretraining, SFT, Image Dataset, Classifier, VAE và sinh ảnh. Các workflow UI ưu tiên Auto;
chỉ giữ các lựa chọn nghiệp vụ như dataset/class/model, không bắt buộc nhập hyperparameter. Giá trị gửi
tường minh qua API vẫn được ghi nhận là `overrides`. GPU được phát hiện không có nghĩa backend train đã
dùng được GPU: build hiện tại vẫn train CPU đơn luồng. Auto Tune là heuristic thận trọng theo phần cứng/
kích thước dữ liệu, không phải thuật toán tìm tối ưu toàn cục hay bằng chứng tăng tốc; cấu hình cuối vẫn
đi qua validation của training API và cần đánh giá validation/test.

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
- Chỉ chạy test benchmark sau khi đã chốt candidate; mỗi test set chỉ được chạy thành công một lần. Nếu cần đánh giá lại, tạo phiên bản test mới và ghi nhận lý do thay đổi.
- Không commit dữ liệu thật, checkpoint, báo cáo sinh ra; không để lộ dữ liệu nhạy cảm/PII.
- Logic quan trọng nằm trong `src/` và có test; notebook chỉ để khám phá.
- Mỗi lần đổi dữ liệu/model/hyperparameter: ghi một dòng vào `docs/experiments.md`.

**Image preflight và decode hiện tại:** `inspect-images` nhận diện chữ ký PNG/JPEG/GIF/BMP/WebP/TIFF,
đọc kích thước khi header hỗ trợ, áp dụng giới hạn tệp/kích thước/số pixel/ước lượng bộ nhớ RGBA8 và tính
SHA-256 theo luồng cho ảnh qua kiểm tra. Batch có giới hạn số tệp và cô lập lỗi từng đường dẫn. Bước
`inspect-images` chỉ là preflight: chưa giải mã pixel, chưa đọc/áp dụng EXIF, chưa đánh giá chất lượng
ảnh và chưa tạo preview. Image Lab (`src/image/decode.rs`) giải mã pixel có giới hạn cho PNG/JPEG/BMP/GIF/WebP
(GIF/WebP động lấy khung hình đầu) sau preflight; TIFF mới chỉ được nhận diện header. Chưa có EXIF, đánh giá chất lượng ảnh hay
augmentation; `Accepted` của preflight không đồng nghĩa ảnh đã được decoder xác thực đầy đủ.

## 5. Triển khai

Xem `deployment/README.md`. API Axum load checkpoint từ `MODEL_PATH` (mặc định
`models/checkpoints/best.json`), validate input, tự scale bằng tham số trong checkpoint và trả về nhãn +
xác suất.

## 6. Giới hạn và trạng thái kiểm chứng

**Giao diện tinh gọn:** điều hướng chính hiện chỉ còn ba trang `Dữ liệu đầu vào`, `Theo dõi huấn luyện` và `Hana Chat`.
Các module chuyên biệt cũ vẫn được giữ trong code/backend để bảo toàn API, model và report; chúng không còn là trang
điều hướng cho người dùng. CSV có schema `f0..fN-1,target` sau khi hợp lệ sẽ tự chuẩn bị và gọi tabular training với
Auto Tune. Training Monitor tự làm mới 5 giây, hiển thị hardware, worker, trạng thái tác vụ, dữ liệu raw đang chờ
adapter và lỗi gần nhất. Chat có khung hội thoại model đã duyệt (khóa nếu chưa có checkpoint production) cùng trợ lý
tra cứu báo cáo dựa trên metrics thực. Auto Tune là preset heuristic có giải thích, không phải tìm kiếm tối ưu toàn
cục. Backend hiện CPU đơn luồng, GPU chỉ được phát hiện chứ chưa train GPU; chưa có telemetry RAM/CPU theo từng process
hoặc stream loss từng epoch cho mọi model.

**Node Fleet (giai đoạn nền tảng):** Training Control Center hiện đọc Node Registry lưu tại
`data/cluster/nodes.json`, hỗ trợ API đăng ký node, heartbeat, trạng thái online/offline và xem trước lựa chọn node
theo CPU/RAM/GPU backend. Cần cấu hình `HANA_NODE_TOKEN`; nên bật thêm `HANA_API_KEY` cho API quản trị và chỉ truyền
token qua HTTPS reverse proxy hoặc VPN/TLS. Scheduler hiện chỉ `preview_only` (`dispatch_enabled=false`): chưa có
Node Agent chỉ đăng ký phần cứng/heartbeat (chạy bằng `cargo run -p hana-api --bin hana-node-agent` trên từng
worker, yêu cầu `HANA_SERVER_URL`, `HANA_NODE_ID`, `HANA_NODE_TOKEN` và `HANA_API_KEY` nếu server bật API key).
Chưa có job queue/lease, truyền dataset/checkpoint hoặc thực thi training từ xa. Vì vậy chưa thể xem đây là
huấn luyện phân tán nhiều máy.

- Lần chạy `cargo test --workspace` gần nhất sau khi bổ sung kiểm soát quyền gỡ node: **61 core unit tests + 3 image integration tests + 4 pipeline tests + 16 hana-api unit tests + 1 Node Agent test + 30 API integration tests = 115/115 đạt**. Các test bao gồm Auto Tune, hardware profile, cluster registry/scheduler preview, kiểm tra HTTPS cho agent và quyền quản trị node. Đây là kiểm thử chức năng; không phải benchmark hiệu năng hay chất lượng hội thoại.
- Đã chạy `cargo check --workspace`, `cargo fmt --all -- --check`, `node --check deployment/assets/app.js`, kiểm tra cú pháp các PowerShell collector, parse JSON Schema/registry/VOER queue và `git diff --check` thành công.
- Đã chạy smoke test trình duyệt thật trên dashboard Image Lab: tạo dataset tổng hợp, tải một và nhiều ảnh PNG lên class mới, huấn luyện classifier, dự đoán ảnh mẫu vừa tải lên và dự đoán ảnh tải lên qua biểu mẫu (preview ảnh, xác suất, không lỗi console). Lượt smoke này đã phát hiện và sửa hai lỗi chặn biểu mẫu: `pattern` HTML không hợp lệ dưới cờ regex `v` của trình duyệt và `step` của learning rate khiến giá trị mặc định `0.01` bị coi là không hợp lệ.
- Đã chạy smoke test CLI `inspect-images` với PNG mẫu và xuất JSON thành công, cùng smoke test API thật (server `hana-api`, `HANA_ROOT` tạm): token dataset/classifier, upload ảnh PNG vào class mới, xem trước ảnh upload, dự đoán ảnh tải lên, train lại classifier có class upload, upload thiếu khóa trả `401`, ảnh giả trả `400`. Image Lab hiện có bounded pixel decoder (PNG/JPEG/BMP), classifier MLP và VAE thử nghiệm; test dùng ảnh hình học tổng hợp, chưa chứng minh khả năng tổng quát hóa trên ảnh thực tế. Ảnh upload nhận PNG/JPEG/BMP/GIF/WebP tối đa 16 MiB, chưa kiểm duyệt nội dung, chưa tự xóa; TIFF chưa decode được (chỉ preflight header); GIF/WebP động lấy khung hình đầu. EXIF, đánh giá chất lượng ảnh và xử lý audio/video chưa hoàn thiện.
- Dashboard có nhập/huấn luyện dữ liệu bảng CSV có nhãn, Image Lab thử nghiệm và Language Model Lab cho bigram/Transformer text, kho Dataset hội thoại JSONL có phiên bản. Đã có corpus hội thoại thử nghiệm (dataset v7, gồm hội thoại/biến thể bề mặt/abstention tự soạn + grounded từ export đã duyệt) và checkpoint experimental (`experimental_unverified_direct_sft`) trả lời đúng một số câu hỏi đơn giản trong phạm vi đã huấn luyện, còn câu ngoài phạm vi được intent gate từ chối ở endpoint preview; vẫn chưa có instruction checkpoint production, chưa có corpus hội thoại thực tế được duyệt ở quy mô lớn và chất lượng tổng quát chưa được xác nhận. Audio/video và dữ liệu đa phương thức chưa hoàn thiện.
- API có xác thực tùy chọn qua `HANA_API_KEY`, access log và request metrics cơ bản; chưa có rate limiting. Docker image chưa được build xác minh trong lượt này.
- Các model hiện hỗ trợ là những mô hình phân loại tabular trong `src/models/`; không nên coi đây là nền tảng deep learning đa phương thức hoàn chỉnh. Dữ liệu mẫu vẫn là dữ liệu tổng hợp; chưa có categorical encoder hoặc probability calibration.
