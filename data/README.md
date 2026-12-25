# Dữ liệu

Nguyên tắc: **raw là bất biến**, mọi biến đổi đi ra các thư mục sau và có thể tái tạo bằng lệnh.

| Thư mục | Vai trò | Ai ghi? |
|---|---|---|
| `raw/<loại>/<ngôn ngữ>/<chủ đề>/` | Đầu vào AI gốc, chia theo loại dữ liệu → ngôn ngữ → chủ đề. Xem `raw/README.md`. | Bạn / bước ingest |
| `raw/tabular/none/general/dataset.csv` | Dữ liệu demo tổng hợp của pipeline baseline. | `hana make-dataset` |
| `interim/` | Kết quả trung gian (lọc, nối nhiều nguồn, làm sạch sơ bộ). | Pipeline của bạn |
| `processed/` | `train.json`, `val.json`, `test.json` đã chia và scale, kèm `mean`/`std` của train. | `hana preprocess` |
| `external/` | Dữ liệu/bảng tham chiếu từ bên thứ ba (nếu cần). | Bạn / script tải |

Schema CSV của pipeline baseline (đặt tại `raw/tabular/none/general/dataset.csv`):

- `f0..f{N-1}`: đặc trưng dạng số thực, không được có `NaN`/`inf`.
- `target`: số nguyên trong `[0, K-1]` với `K = data.n_classes`.

Với dữ liệu ảnh/audio/video/text thật: đặt đúng lá theo `raw/README.md`, rồi viết loader tương ứng trong
`src/data/` (thay cho phần đọc CSV của baseline). Không commit dữ liệu thật hoặc file sinh ra; `.gitignore`
đã chặn nội dung các thư mục này. Dữ liệu nhạy cảm cần quy trình riêng (mã hóa, phân quyền, kiểm soát
truy cập).
