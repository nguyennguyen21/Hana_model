# Model Card

- **Tên / phiên bản:** Hana baseline `softmax-regression` 0.1.0 (Rust, `ndarray`)
- **Bài toán:** phân loại nhiều lớp trên đặc trưng dạng bảng (demo: 4 đặc trưng, 3 lớp)
- **Họ model:** hồi quy logistic đa thức (tuyến tính), tối ưu bằng mini-batch SGD
- **Dữ liệu huấn luyện:** `synthetic-blobs` — xem `docs/data_card.md`
- **Cấu hình:** `configs/train.json` (`seed=42`, `l2=0.001`, `learning_rate=0.2`, `batch_size=64`, `epochs=100`)
- **Chọn checkpoint:** theo validation loss thấp nhất; test set không tham gia chọn model
- **Định dạng checkpoint:** JSON tại `models/checkpoints/best.json` (trọng số, bias, `mean`/`std`, metadata)
- **Chỉ số đánh giá:** accuracy, loss, precision/recall/F1 theo lớp, confusion matrix (`reports/metrics/test_metrics.json`)
- **Kết quả tham chiếu:** chạy cùng mã nguồn trên Rust Playground stable (`rand 0.8.8`, `ndarray 0.17.2`,
  `csv 1.4.0`; chưa chạy trực tiếp bằng `cargo` do Smart App Control chặn toolchain trên máy chuyển đổi):
  split `900/300/300`, epoch tốt nhất `100/100`, `val_loss=0.016909`, `val_accuracy=1.0`,
  `test_loss=0.016655`, `test_accuracy=1.0`. Khi chạy `cargo`, hãy đối chiếu lại và cập nhật
  `reports/metrics/*.json` + `docs/experiments.md`.
- **Cách dùng:** `cargo run --release -- predict --checkpoint models/checkpoints/best.json --input <csv>`
- **Hạn chế:** chỉ học quan hệ tuyến tính; dữ liệu demo là tổng hợp và khá dễ tách với seed hiện tại (đạt
  100% nên chưa thể hiện hành vi trên dữ liệu khó/ồn ào); chưa hiệu chuẩn xác suất; chưa đánh giá
  công bằng theo nhóm; chưa xử lý giá trị thiếu hoặc đặc trưng phân loại; checkpoint JSON chỉ phù hợp model nhỏ
- **Khi nào cần huấn luyện lại:** dữ liệu mới hoặc phân phối thay đổi, đổi tiền xử lý, đổi schema đầu vào
- **Ngày cập nhật:** 2026-12-24
- **Người phụ trách:** điền khi dùng cho dự án thật
