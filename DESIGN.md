# Face Attendance

Hướng dẫn giao diện cho ứng dụng điểm danh tại phòng học và trang quản lý của giảng viên, quản trị viên.

Tham khảo [Linear trên getdesign.md](https://getdesign.md/linear.app/design-md). Bản điều chỉnh này dùng nền sáng, đường phân cách mảnh và sắc tím gần với giao diện desktop hiện có. Các thông số dưới đây được chọn riêng cho dự án.

## Thứ tự ưu tiên

Ở phòng học, sinh viên cần nhìn thấy mình trong khung hình, biết kết quả đã được lưu chưa và biết cần làm gì tiếp theo. Trên web, giảng viên cần xác định đúng lớp, đúng buổi và tìm nhanh một sinh viên. Mỗi màn hình chỉ có một thao tác chính nổi bật.

## Màu sắc

| Vai trò | Màu chữ hoặc nét | Nền | Cách dùng |
| --- | --- | --- | --- |
| Nội dung | #202534 | #FFFFFF | Tiêu đề, tên, dữ liệu |
| Thông tin phụ | #586174 | #F7F8FB | Nhãn, thời gian, nền trang |
| Phân cách | #E2E5ED | #FFFFFF | Đường kẻ bảng, viền thẻ |
| Thao tác chính | #FFFFFF | #6046CA | Nút chính, chuyển nền sang #5037B5 khi rê chuột |
| Đang chọn | #5037B5 | #F0EDFF | Mục điều hướng, hàng đã chọn |
| Thành công | #116743 | #E7F7EF | Đã ghi nhận |
| Cần chú ý | #884600 | #FFF3D9 | Đi muộn, cần thử lại |
| Lỗi | #A32335 | #FDECEF | Không thể lưu, mất kết nối |

Giữ màu gốc của video. Dùng nền #151821 cho khoảng trống quanh ảnh. Luôn ghép màu trạng thái với biểu tượng và chữ. Tránh gradient, hiệu ứng phát sáng và bóng đổ dày.

## Chữ và khoảng cách

- Web dùng Inter nếu có, sau đó đến Segoe UI, system-ui và sans-serif. Desktop dùng Segoe UI. Kiểm tra dấu tiếng Việt ở cả chữ đậm và chữ thường.
- Tiêu đề trang 24/32 px, tiêu đề nhóm 18/26 px, nội dung 14/22 px, nhãn phụ 13/20 px. Số đầu là cỡ chữ, số sau là chiều cao dòng. Dùng độ đậm 400 và 600.
- Kết quả nhận diện 22/30 px, đồng hồ 32/40 px. Dùng chữ số có độ rộng cố định cho thời gian để bố cục đứng yên khi đếm ngược.
- Dùng các khoảng 4, 8, 12, 16, 24 và 32 px. Lề trang 24 px, đệm thẻ 16 px, khoảng cách giữa các nhóm 16 px. Bo góc thẻ 12 px, nút và ô nhập 8 px. Tránh lồng nhiều thẻ.

## Desktop tại phòng học

Ở kích thước mặc định 1120 × 720, dành thanh trên cùng cho tên lớp, buổi học, trạng thái kết nối và thao tác đồng bộ. Bên dưới chia hai cột, cách nhau 16 px.

- **Cột trái** chiếm khoảng hai phần ba chiều rộng. Hiển thị video theo đúng tỉ lệ, căn giữa. Đặt hướng dẫn ngay dưới video để không che mặt. Khi camera tắt, hiển thị “Đồng bộ buổi học để bật camera”.
- **Cột phải** hiển thị hạn điểm danh, kết quả gần nhất và danh sách đã ghi nhận theo thời gian giảm dần. Giữ đồng hồ và kết quả cố định khi cuộn danh sách. Đặt tổng số bên cạnh tiêu đề danh sách.
- **Kết quả** đặt thông báo lên đầu, tiếp theo là tên, mã sinh viên và thời gian. Khi đổi người, xóa thông tin cũ trước khi hiển thị kết quả mới. Chỉ hiện thao tác tìm sinh viên hoặc gửi yêu cầu thêm vào lớp khi phù hợp.
- **Cửa sổ hẹp** giảm lề xuống 12 px rồi chuyển danh sách xuống dưới. Luôn giữ khung hình và phản hồi nhận diện trong vùng nhìn thấy.

| Tình huống | Thông báo mẫu |
| --- | --- |
| Sẵn sàng | Nhìn thẳng vào camera |
| Đang gửi kết quả | Đang lưu điểm danh… |
| Máy chủ xác nhận | Đã điểm danh lúc 07:32 |
| Đã có bản ghi | Bạn đã điểm danh lúc 07:32 |
| Chưa nhận diện được | Đưa mặt vào giữa khung hình và thử lại |
| Không nhận được phản hồi | Chưa xác nhận được kết quả. Hãy báo giảng viên. |

Chỉ hiển thị thành công sau khi máy chủ xác nhận. Cập nhật nội dung tại chỗ, tránh mở hộp thoại hoặc phát lại hiệu ứng theo từng khung hình.

## Web quản lý

- Thanh điều hướng rộng 224 px trên màn hình lớn. Chỉ hiển thị mục phù hợp với vai trò. Đánh dấu trang hiện tại bằng nền tím nhạt và chữ đậm.
- Đặt tên lớp và ngày học trên cùng. Bên dưới là số lượng theo trạng thái, ô tìm theo tên hoặc mã và bộ lọc. Giữ bộ lọc khi mở rồi đóng chi tiết sinh viên.
- Bảng điểm danh có các cột Mã sinh viên, Họ tên, Trạng thái và Thời gian. Hàng cao tối thiểu 48 px, tiêu đề cột cố định khi cuộn. Căn trái mã để giữ các số 0 đầu. Cho phép tên dài xuống dòng.
- Dưới 768 px, thu điều hướng vào menu. Mỗi sinh viên chiếm hai dòng, tên và trạng thái ở trên, mã và thời gian ở dưới. Giữ ô tìm kiếm dễ truy cập.
- Phân biệt “Chưa có lượt điểm danh” với “Không tìm thấy sinh viên phù hợp”. Với trường hợp thứ hai, hiện nút “Xóa bộ lọc”.

## Tương tác và kiểm tra

Nút và ô nhập cao tối thiểu 40 px, tăng lên 44 px trên màn hình cảm ứng. Dùng nhãn cố định cho ô nhập. Khi điều hướng bằng bàn phím, viền tím 2 px cách phần tử 2 px. Khi gửi dữ liệu, khóa thao tác gửi lặp và ghi rõ tiến trình trên nút.

Kiểm tra ở 1120 × 720 trên desktop, 1366 × 768 và 390 × 844 trên web. Thử với tên tiếng Việt dài, danh sách trống, lớp đông, camera tắt và máy chủ chậm. Đảm bảo người dùng đọc được kết quả ngay cả khi không phân biệt được màu.
