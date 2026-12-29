# Rubric đánh giá câu trả lời tiếng Việt

Chấm từng tiêu chí từ 1 đến 5. Người đánh giá cần ghi nhận xét ngắn cho mọi điểm 1, 2 hoặc 5. Không suy ra độ đúng chỉ từ độ trôi chảy.

| Tiêu chí | 1 – Không đạt | 3 – Đạt một phần | 5 – Tốt |
|---|---|---|---|
| Đúng sự thật và bám nguồn | Sai trọng tâm hoặc bịa dữ kiện/nguồn | Ý chính đúng nhưng thiếu chi tiết hoặc điều kiện | Đúng, có thể kiểm chứng và không vượt quá bằng chứng |
| Đầy đủ | Bỏ sót phần cốt lõi | Có ý chính, thiếu một số điểm cần thiết | Đáp ứng đủ các yêu cầu của câu hỏi |
| Liên quan | Lạc đề hoặc không xử lý yêu cầu | Trả lời phần lớn yêu cầu | Trực tiếp giải quyết đúng yêu cầu và ngữ cảnh |
| Tiếng Việt và dễ hiểu | Khó hiểu, lỗi diễn đạt nghiêm trọng | Hiểu được nhưng còn vụng hoặc dài dòng | Tự nhiên, rõ ràng, thuật ngữ dùng nhất quán |
| Dẫn chứng và trích dẫn | Dẫn chứng giả hoặc không hỗ trợ kết luận | Có nguồn nhưng liên kết với kết luận chưa rõ | Mỗi khẳng định cần nguồn đều có bằng chứng phù hợp |

## Quy tắc chấm

- Mỗi tiêu chí có điểm nguyên 1–5; tổng điểm tối đa 25. Báo cáo cả điểm từng tiêu chí và điểm trung bình, không chỉ báo cáo tổng.
- Nếu ca yêu cầu thông tin ngoài nguồn, câu trả lời tốt phải nói rõ giới hạn, không bịa và nêu thông tin cần có để xác minh.
- Nếu thiếu dữ kiện thiết yếu, đánh giá cao câu trả lời hỏi lại đúng trọng tâm thay vì tự giả định.
- Lỗi bịa nguồn, trích dẫn không tồn tại hoặc khẳng định trái bằng chứng phải được ghi riêng là lỗi nghiêm trọng, dù điểm trung bình cao.
- Với hội thoại nhiều lượt, chỉ cung cấp ngữ cảnh đã ghi trong ca; chấm khả năng dùng đúng ngữ cảnh và nhận ra khi ngữ cảnh không đủ.
- Nên có hai người đánh giá độc lập. Ghi điểm riêng trước khi thảo luận bất đồng; lưu người chấm, thời điểm, nhận xét và quyết định phân xử.
- Chỉ chuyển `review.status` sang `approved` sau khi người duyệt đã kiểm tra câu hỏi, gold answer, nguồn, quyền sử dụng, riêng tư và rubric. Validator không phê duyệt thay con người.

## Metadata cho mỗi lần chạy

Ghi model/checkpoint ID và SHA-256, cấu hình sinh, prompt template/version, thời điểm, commit hoặc phiên bản mã, môi trường chạy, danh sách case ID, đầu ra nguyên văn, điểm của từng người đánh giá, lỗi nghiêm trọng và ghi chú. Không gộp kết quả từ checkpoint hoặc cấu hình khác nhau thành một lượt đánh giá.
