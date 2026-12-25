# Nhật ký thí nghiệm

Ghi lại mỗi lần thay đổi dữ liệu, model hoặc hyperparameter. Một dòng = một thí nghiệm có thể tái tạo
(config + seed + commit). Chỉ điền cột **Test accuracy** cho ứng viên cuối cùng.

| ID | Ngày | Thay đổi so với trước | Config / commit | Val loss | Val accuracy | Test accuracy | Quyết định |
|---|---|---|---|---|---|---|---|
| E001 | 2026-12-24 | Baseline Rust: softmax regression, lr=0.2, batch=64, epochs=100, l2=0.001 | `configs/train.json` / chưa có commit | 0.016909 | 1.0 | 1.0 | Baseline tham chiếu (đo qua Rust Playground stable; chưa chạy `cargo` trực tiếp do Smart App Control chặn toolchain trên máy chuyển đổi) |
|  |  |  |  |  |  |  |  |

Ghi chú:

- Chạy `cargo run --release -- train --config configs/train.json` rồi điền val loss/accuracy từ
  `reports/metrics/train_metrics.json`; chỉ điền test accuracy sau khi chốt model.
- Thử thay đổi **một** yếu tố mỗi lần (ví dụ `learning_rate`, `l2`, kiến trúc) để biết yếu tố nào tạo khác biệt.
- Nếu kết quả tốt hơn trên val, cập nhật `docs/model_card.md`.
