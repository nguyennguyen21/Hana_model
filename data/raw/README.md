# `data/raw` — đầu vào AI theo loại / ngôn ngữ / chủ đề

Mọi dữ liệu gốc đi vào theo đúng một đường dẫn:

```text
data/raw/<loại dữ liệu>/<ngôn ngữ>/<chủ đề>/<tên-file>
```

## 1. Loại dữ liệu (tầng 1)

| Thư mục | Dùng cho |
|---|---|
| `text/` | Văn bản: bài viết, hội thoại, tài liệu, email, code, CSV văn bản… |
| `image/` | Ảnh, scan, ảnh chụp màn hình, biểu đồ, ảnh y tế… |
| `audio/` | File âm thanh: giọng nói, nhạc, bản ghi, podcast… |
| `video/` | Video, clip, bản ghi hình có hoặc không có tiếng… |
| `tabular/` | Dữ liệu bảng: CSV, Parquet, Excel đã chuyển sang bảng… |
| `multimodal/` | Một mẫu gồm nhiều loại đi liền nhau (ví dụ video + phụ đề + metadata) |
| `other/` | Loại khác: 3D, cảm biến, đồ thị, time-series thô… |

Cần thêm loại mới (ví dụ `timeseries/`, `graph/`, `sensor/`)? Tạo thư mục cùng cấp với tên viết thường,
không dấu, và giữ nguyên quy tắc `<ngôn ngữ>/<chủ đề>` bên dưới.

## 2. Ngôn ngữ (tầng 2)

Đặt tên bằng mã ISO 639-1 viết thường. Năm thư mục mặc định đã tạo sẵn:

| Mã | Ý nghĩa |
|---|---|
| `vi` | Tiếng Việt |
| `en` | Tiếng Anh |
| `multi` | Nội dung chứa nhiều ngôn ngữ (ví dụ phụ đề song ngữ) |
| `none` | Không gắn với ngôn ngữ nào (ảnh không chữ, dữ liệu bảng, audio không lời…) |
| `und` | Chưa xác định được ngôn ngữ |

Ví dụ thêm mới: `ja` (tiếng Nhật), `ko` (tiếng Hàn), `fr` (tiếng Pháp), `zh` (tiếng Trung).
Với ảnh/video: dùng ngôn ngữ của chữ/speech xuất hiện trong nội dung; nếu không có thì dùng `none`.
Với `tabular`: thường dùng `none`; nếu cột dữ liệu là văn bản một ngôn ngữ cụ thể thì dùng mã ngôn ngữ đó.

## 3. Chủ đề (tầng 3)

Tám chủ đề mặc định đã tạo sẵn cho mọi cặp loại × ngôn ngữ:

| Thư mục | Chủ đề |
|---|---|
| `general` | Tổng hợp, không thuộc chủ đề chuyên biệt nào |
| `news` | Thời sự, tin tức |
| `education` | Giáo dục, học tập |
| `technology` | Công nghệ, lập trình, AI |
| `business` | Kinh doanh, tài chính, thương mại |
| `entertainment` | Giải trí, phim, nhạc, trò chơi |
| `health` | Sức khỏe, y tế |
| `other` | Chủ đề khác chưa có thư mục riêng |

Thêm chủ đề mới: tạo thư mục cùng cấp, tên viết thường không dấu, nối bằng `-` (ví dụ `khoa-hoc`,
`the-thao`, `du-lich`). Chỉ cần tạo ở những ngôn ngữ thực sự có dữ liệu; không bắt buộc nhân rộng.

## 4. Quy ước đặt file

- Tên file viết thường, không dấu, nối bằng `-`, có số thứ tự nếu cần: `bai-giang-01.txt`,
  `phong-van-2026-01.wav`. Luôn giữ phần mở rộng đúng định dạng.
- Một file chỉ nằm ở **một** lá. Không nhân bản file sang nhiều thư mục; nếu một mẫu thuộc nhiều chủ đề,
  chọn chủ đề chính hoặc đặt ở `general`.
- Không rõ ngôn ngữ → `und`; không rõ chủ đề → `other` hoặc `general`.
- Thông tin nguồn, giấy phép, nhãn, người thu thập, ngày tạo… ghi vào manifest (ví dụ
  `metadata.csv`/`manifest.json`) hoặc `docs/data_card.md`, không nhồi hết vào tên file.
- Không sửa trực tiếp file trong `data/raw/` sau khi đã đưa vào; mọi biến đổi ghi ra `data/interim/` hoặc
  `data/processed/`.
- Không commit dữ liệu thật (`.gitignore` đã chặn nội dung `data/raw/`). Các thư mục rỗng không được git
  theo dõi; khi clone mới, tạo lại theo quy ước trong file này.

## 5. Ví dụ

```text
data/raw/text/vi/education/bai-giang-01.txt
data/raw/text/en/technology/rust-ownership.md
data/raw/image/none/general/anh-san-pham-001.jpg
data/raw/image/vi/news/anh-su-kien-01.png
data/raw/audio/vi/health/phong-van-bac-si.wav
data/raw/video/en/technology/demo-san-pham.mp4
data/raw/tabular/none/general/dataset.csv        # dữ liệu demo do `hana make-dataset` sinh ra
data/raw/multimodal/vi/news/phong-su-so.json
data/raw/other/none/other/cam-bien-3d.bin
```
