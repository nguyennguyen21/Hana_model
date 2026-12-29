# Bộ benchmark hỏi đáp tiếng Việt của Hana

Thư mục này chứa bộ câu hỏi đánh giá độc lập, câu trả lời chuẩn (gold answer), bằng chứng nguồn, rubric chấm điểm và trạng thái duyệt của con người. Bộ benchmark phục vụ đánh giá chất lượng trả lời; không tự động trở thành dữ liệu SFT hoặc dữ liệu huấn luyện.

## Thành phần

- `manifest.json`: phiên bản, mục đích, số lượng, chính sách sử dụng và hash của `cases.jsonl`.
- `cases.jsonl`: mỗi dòng là một ca hỏi đáp độc lập, có câu trả lời chuẩn, trích dẫn nguồn và trạng thái duyệt riêng.
- `schema.json`: JSON Schema Draft 2020-12 cho manifest và bản ghi.
- `RUBRIC.md`: thang điểm và quy tắc chấm thống nhất.
- `human-review-template.csv`: phiếu ghi nhận hai lượt đánh giá độc lập, quyết định duyệt, điểm từng tiêu chí và lỗi nghiêm trọng.
- `../../../../tools/build_vi_qa_eval_payload.py`: chuyển các ca đã được con người duyệt thành payload cho API evaluation set (không chuyển thành dữ liệu huấn luyện).
- `../../../../tools/validate_vi_qa_benchmark.py`: kiểm tra cấu trúc, hash và bằng chứng nguồn tại máy cục bộ.

## Trạng thái ban đầu

Các ca hiện có được biên soạn từ tài liệu trong repository và có dấu vết nguồn gồm đường dẫn, SHA-256, số dòng và trích đoạn. Tất cả đều ở trạng thái `pending`; gold answer chỉ là bản nháp chờ người có thẩm quyền kiểm tra. Không dùng kết quả của bộ này để tuyên bố chất lượng mô hình trước khi hoàn tất duyệt và đánh giá.

## Chạy kiểm tra

Từ thư mục gốc repository:

```powershell
python tools/validate_vi_qa_benchmark.py
```

Validator chỉ kiểm tra tính toàn vẹn và cấu trúc. Nó không xác thực tính đúng đắn chuyên môn thay cho người duyệt.

## Quy trình đánh giá của con người

1. Hai người đánh giá độc lập đọc từng câu hỏi, câu trả lời chuẩn, đoạn nguồn và rubric.
2. Điền phiếu `human-review-template.csv`: định danh người chấm, thời điểm UTC, quyết định, năm điểm số 1–5, lỗi nghiêm trọng và nhận xét.
3. Chỉ người có thẩm quyền mới được cập nhật `review.status`, `reviewer`, `reviewed_at` và ghi chú trong `cases.jsonl`. Không ghi tên người chấm thay cho họ.
4. Tính lại `cases_sha256` trong `manifest.json`, cập nhật số lượng/category nếu có thay đổi rồi chạy validator.
5. Chỉ chạy benchmark tính điểm sau khi các ca sử dụng đã được duyệt. Giữ nguyên đầu ra mô hình, checkpoint hash và cấu hình sinh để có thể tái lập.

Hiện tại có 3 ca nháp và 0 ca được duyệt. Vì vậy bộ này mới là nền tảng benchmark có đáp án/rubric và quy trình human review, chưa phải kết quả đánh giá chất lượng Hana.

Sau khi tất cả ca đã được duyệt, đặt `manifest.status` thành `approved_for_evaluation`, cập nhật hash rồi chạy:

```powershell
python tools/build_vi_qa_eval_payload.py
```

Script sẽ chặn nếu còn ca chưa duyệt; khi hợp lệ, payload được tạo ở `reports/language/benchmark/evaluation-set-payload.json` để gửi tới `POST /api/language/evaluation-sets`.
