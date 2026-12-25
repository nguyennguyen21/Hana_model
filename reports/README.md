# Báo cáo

- `metrics/train_metrics.json`: lịch sử train, epoch tốt nhất, val loss/accuracy (do `hana train` sinh ra).
- `metrics/test_metrics.json`: accuracy, loss, precision/recall/F1 theo lớp, confusion matrix trên test.
- `figures/`: biểu đồ từ notebook hoặc script đánh giá (learning curve, confusion matrix...).

Test set chỉ dùng để báo cáo kết quả cuối cùng; không dùng để chọn hyperparameter hay checkpoint.
Không commit file sinh ra (đã có trong `.gitignore`).
