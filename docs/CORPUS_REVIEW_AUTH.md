# Kiểm duyệt corpus và giới hạn xác thực

## Duyệt từ giao diện local

- Giao diện corpus không yêu cầu nhập reviewer token.
- API chỉ cho phép quyết định không có reviewer credential khi kết nối TCP được xác định là loopback (`127.0.0.1` hoặc `::1`). Server mặc định bind `127.0.0.1:8000`.
- Quyết định local được ghi với reviewer ID dạng `local-session:<Windows account>` để truy vết phiên thao tác. Đây chỉ là nhãn tài khoản local, không chứng minh người đang thao tác là đúng cá nhân.
- Mọi quyết định local có `identity_verified=false` và `authenticated_reviewer_id=null`, kể cả khi người dùng chọn trạng thái `approved`.
- Không dùng `HANA_API_KEY`, tên hiển thị hoặc username tự khai báo làm reviewer credential.

## Reviewer từ xa / xác thực mạnh

- Kết nối không phải loopback phải cung cấp reviewer credential riêng được cấu hình ở server (`HANA_REVIEWER_TOKENS`). Thiếu hoặc sai credential trả HTTP 403.
- `HANA_API_KEY` chỉ bảo vệ API/dashboard; không thay thế reviewer identity.
- Token reviewer không được nhập, lưu hoặc nhúng trong giao diện corpus local. Nếu triển khai remote, cần cấu hình credential ở môi trường server và bảo vệ đường truyền bằng HTTPS.

## Điều kiện export và huấn luyện

- Chỉ `approved` không đủ để export. Bản ghi còn phải có reviewer identity được xác thực (`identity_verified=true` và `authenticated_reviewer_id` hợp lệ), license allowlist và bằng chứng license, các xác nhận privacy/factuality/safety, evidence hợp lệ, và không có dấu hiệu dữ liệu cá nhân.
- Vì vậy, quyết định `approved` từ phiên local chỉ là quyết định kiểm duyệt được ghi nhận để người dùng theo dõi; nó không đủ điều kiện đưa vào SFT/production export.
- Automated screening không thay thế việc người thật đọc nội dung, kiểm tra nguồn hoặc xác minh quyền sử dụng.

## Lịch sử và tính toàn vẹn

- Mỗi quyết định được ghi vào `review_audit.jsonl` với sequence, previous-event hash và SHA-256 event hash. `manifest.json` giữ projection `review_events` để giao diện hiển thị.
- Hana đối chiếu audit journal với manifest và snapshot review mới nhất trước các thao tác nhạy cảm. Sai lệch, event mồ côi, sample trùng hoặc thay đổi trường kiểm duyệt sẽ khiến thao tác bị từ chối (fail closed).
- Hash chain giúp phát hiện sửa đổi thông thường, không phải chữ ký số. Quản trị viên có quyền sửa cả journal và manifest vẫn có thể tái tạo chuỗi; cần sao lưu riêng để tăng khả năng kiểm toán.
- Không chỉnh tay hai file audit. Nếu phát hiện `invalid` hoặc `manifest_mismatch`, dừng duyệt và khôi phục cặp file nhất quán từ bản sao lưu.
