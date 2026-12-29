# Nhật ký thí nghiệm

Ghi lại mỗi lần thay đổi dữ liệu, model hoặc hyperparameter. Một dòng = một thí nghiệm có thể tái tạo
(config + seed + commit). Chỉ điền cột **Test accuracy** cho ứng viên cuối cùng.

| ID | Ngày | Thay đổi so với trước | Config / commit | Val loss | Val accuracy | Test accuracy | Quyết định |
|---|---|---|---|---|---|---|---|
| E001 | 2026-12-24 | Baseline Rust: softmax regression, lr=0.2, batch=64, epochs=100, l2=0.001 | `configs/train.json` / chưa có commit | 0.016909 | 1.0 | 1.0 | Baseline tham chiếu (đo qua Rust Playground stable; chưa chạy `cargo` trực tiếp do Smart App Control chặn toolchain trên máy chuyển đổi) |
| E002 | 2026-12-29 | Thêm sequence-level training cho instruction SFT (một forward/backward cho cả câu, loss trên mọi token response) thay cho per-token thuần túy; benchmark 3 epochs d64/2-layer/seq256: 74s thay vì ~994s/epoch kiểu cũ | `src/language/transformer.rs` + `src/language/train.rs`, finite-difference test cho sequence gradient | — | — | — | Giữ nguyên per-token path cho pretrain/evaluate; workspace tests pass |
| E003 | 2026-12-29 | SFT trực tiếp từ đầu bằng dataset v3 (282 records: 35 grounded + 35 recall theo chủ đề + 77 fluency từ pretrain export đã duyệt + 45 hội thoại lặp ×3), thay checkpoint 5.208 tham số 1-epoch trước đây | d_model=64, heads=4, layers=2, ff=256, vocab=2000, seq=256, epochs=35, lr=0.003, batch=4 sequences, seed=42 → `models/language/chat/hana-chat-1798526558-3.json` (374.352 tham số) | 4.197 (cuối); tốt nhất ~3.16 ở epoch 21 | — | — (chưa có test partition cho pipeline direct) | Chỉ experimental (`experimental_unverified_direct_sft`), temperature UI 0.4; chưa đủ điều kiện production |
|  |  |  |  |  |  |  |  |

Ghi chú:

- Chạy `cargo run --release -- train --config configs/train.json` rồi điền val loss/accuracy từ
  `reports/metrics/train_metrics.json`; chỉ điền test accuracy sau khi chốt model.
- Thử thay đổi **một** yếu tố mỗi lần (ví dụ `learning_rate`, `l2`, kiến trúc) để biết yếu tố nào tạo khác biệt.
- Nếu kết quả tốt hơn trên val, cập nhật `docs/model_card.md`.
