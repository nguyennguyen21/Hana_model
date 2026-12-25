# Model artifacts

- `checkpoints/best.json`: checkpoint tốt nhất theo validation loss, do `hana train` sinh ra. Chứa:
  - `weights`: ma trận `(n_features, n_classes)`
  - `bias`: vector `(n_classes,)`
  - `l2`, `mean`, `std`
  - `metadata`: `n_features`, `n_classes`, `l2`, `seed`, `best_epoch`, `val_loss`, `val_accuracy`
- Không commit checkpoint (đã có trong `.gitignore`).

JSON chỉ phù hợp cho baseline nhỏ và dễ đọc. Với model lớn, dùng định dạng nhị phân như `safetensors`
hoặc ONNX, thêm thư mục `exported/` cho model đã chuyển đổi sang định dạng phục vụ và registry nếu cần.
Không sửa tay file checkpoint; mỗi checkpoint nên ghi rõ config và commit sinh ra nó (xem
`reports/metrics/train_metrics.json` và `docs/experiments.md`).
