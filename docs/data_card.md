# Data Card

> Cập nhật mỗi khi dữ liệu thay đổi. Bản mẫu hiện dùng dữ liệu tổng hợp; điền lại toàn bộ khi dùng dữ liệu thật.

- **Tên bộ dữ liệu:** `synthetic-blobs` (demo)
- **Phiên bản / ngày tạo:** 0.1.0 / 2026-12-24 (sinh lại theo `seed` trong `configs/train.json`)
- **Vị trí:** `data/raw/tabular/none/general/dataset.csv`
  - Loại: `tabular` · Ngôn ngữ: `none` (không gắn ngôn ngữ) · Chủ đề: `general`
  - Quy ước cây đầu vào: xem `data/raw/README.md`
- **Nguồn & giấy phép:** sinh tổng hợp bằng `hana make-dataset`, không chứa dữ liệu cá nhân
- **Mục đích sử dụng:** minh họa pipeline phân loại nhiều lớp; không dùng để ra quyết định thực tế
- **Đơn vị quan sát:** một dòng CSV = một mẫu
- **Schema:** `f0..f3` (float, hữu hạn), `target` (int trong `0..2`)
- **Số lượng mẫu:** `data.n_samples` (mặc định 1500)
- **Phân phối nhãn:** gần đều (~1/3 mỗi lớp) do sinh ngẫu nhiên; kiểm tra lại sau khi sinh
- **Giá trị thiếu / trùng lặp / ngoại lai:** không có ở dữ liệu demo; `preprocess` từ chối `NaN`/`inf` và sai kiểu
- **Cách chia:** stratified theo lớp; `val_size=0.2`, `test_size=0.2`, seed cố định; test chỉ dùng để báo cáo cuối
- **Tiền xử lý:** chuẩn hóa z-score, chỉ fit trên train (`mean`, `std` lưu trong `data/processed/*.json` và checkpoint)
- **Rủi ro thiên lệch / quyền riêng tư:** không có với dữ liệu demo; với dữ liệu thật cần mô tả nguồn, nhóm thiếu đại diện, PII và giấy phép
- **Kiểm tra chất lượng bắt buộc:** đủ cột, đúng kiểu, không `NaN`/`inf`, nhãn nằm trong `[0, K-1]`, mỗi lớp đủ mẫu cho cả 3 split

## Ghi chú cho dữ liệu thật

Khi thay bằng dữ liệu thật, mô tả thêm cho từng nhóm `<loại>/<ngôn ngữ>/<chủ đề>`: số lượng file, dung
lượng, nguồn, giấy phép, ngôn ngữ thực tế, chủ đề, người thu thập và các rủi ro (PII, bản quyền, thiên
lệch). Không đưa dữ liệu nhạy cảm vào repo.
