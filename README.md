# Hệ thống điểm danh bằng khuôn mặt

Ứng dụng quản lý người dùng, học phần, lớp học và buổi điểm danh. Quản trị viên và giảng viên thao tác trên giao diện web; ứng dụng desktop tại phòng học dùng camera để nhận diện và gửi kết quả về máy chủ.

## Yêu cầu

- Git
- Python 3.12
- PostgreSQL 16
- Webcam cho máy chạy ứng dụng desktop
- Kết nối Internet lần đầu để tải các model AI nếu chúng chưa có trong thư mục `models/`

## Cài đặt lần đầu

### 1. Tải mã nguồn

```bash
git clone https://github.com/2312794-art/diem_danh_khuon_mat_don.git
cd diem_danh_khuon_mat_don
```

### 2. Tạo cơ sở dữ liệu PostgreSQL

Tạo user và database bằng tài khoản quản trị PostgreSQL. Ví dụ trong `psql`:

```sql
CREATE USER faceattend WITH PASSWORD 'doi_mat_khau_nay';
CREATE DATABASE faceattend OWNER faceattend;
```

### 3. Tạo môi trường Python và cài thư viện

Tại thư mục gốc của dự án:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo rồi cài các thư viện:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 4. Cấu hình kết nối cơ sở dữ liệu

Sao chép `.env.example` thành `.env` tại thư mục gốc:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Mở `.env` và đặt `DATABASE_URL` theo user, mật khẩu, host, port và database của bạn. Ví dụ:

```env
DATABASE_URL=postgresql+psycopg2://faceattend:doi_mat_khau_nay@127.0.0.1:5432/faceattend
```

Nếu mật khẩu chứa ký tự đặc biệt như `@` hoặc `/`, hãy URL-encode mật khẩu trong URL kết nối.

## Khởi chạy ứng dụng

### Máy chủ và giao diện web

Từ thư mục gốc, kích hoạt môi trường Python nếu chưa kích hoạt, sau đó chạy API từ thư mục `backend`:

```powershell
cd backend
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Khi chạy lần đầu, ứng dụng tự tạo các bảng trong database và tạo tài khoản quản trị mặc định nếu tài khoản đó chưa tồn tại. Mở các địa chỉ sau trên trình duyệt:

- Giao diện web: <http://127.0.0.1:8000>
- Tài liệu API: <http://127.0.0.1:8000/docs>

Hãy dùng giao diện web được phục vụ từ máy chủ thay vì mở trực tiếp `web/index.html`.

### Ứng dụng desktop tại phòng học

Mở một cửa sổ terminal khác tại thư mục gốc của dự án, kích hoạt cùng môi trường Python rồi chạy:

```powershell
python desktop\attendance_app.py
```

Trong ứng dụng desktop:

1. Nhập địa chỉ API (mặc định `http://127.0.0.1:8000`) và mã phòng đã khai báo cho lớp.
2. Trên web, giảng viên mở buổi điểm danh cho đúng lớp và mã phòng.
3. Bấm **Đồng bộ session** trên desktop; khi đồng bộ thành công, bấm **Bắt đầu camera**.

Nếu desktop chạy trên máy khác, nhập địa chỉ máy chủ có thể truy cập từ máy đó, ví dụ `http://192.168.1.10:8000`. Máy chủ và firewall cần cho phép kết nối tới cổng 8000.

## Bắt đầu sử dụng

Tài khoản mặc định khi database chưa có tài khoản admin:

```text
Tên đăng nhập: admin
Mật khẩu:      admin123
```

Ứng dụng chưa có chức năng tự đăng ký tài khoản. Admin đăng nhập và tạo tài khoản cho giảng viên, sinh viên trong mục **Người dùng**. Để thêm nhiều sinh viên, tải file Excel mẫu tại mục này, điền MSSV, họ tên, tên lớp đã tạo, mật khẩu và chèn ảnh khuôn mặt vào cột **Hình ảnh** trên cùng hàng; sau đó tải file `.xlsx` lên. File Excel tối đa 50 MB; MSSV phải duy nhất, tối đa 500 sinh viên mỗi lần, mật khẩu ít nhất 6 ký tự. Username được tạo tự động bằng MSSV. Ảnh hợp lệ sẽ chờ Admin phê duyệt trước khi dùng để nhận diện.

Admin, giảng viên và sinh viên có thể xem/cập nhật hồ sơ của mình trong mục **Thông tin cá nhân**. Họ tên, email, số điện thoại và mật khẩu có thể thay đổi; username và MSSV (nếu có) được giữ cố định. Username không hiển thị trong hồ sơ của giảng viên và sinh viên.

Sau đó:

1. **Admin:** tạo học phần và lớp học; gán giảng viên và điền mã phòng cho lớp.
2. **Giảng viên:** thêm sinh viên vào lớp, chọn lớp và mã phòng để mở buổi điểm danh.
3. **Sinh viên:** đăng nhập, gửi ảnh khuôn mặt trong mục **Cập nhật khuôn mặt**, rồi chờ admin phê duyệt.
4. **Admin:** duyệt hoặc từ chối ảnh trong mục **Phê duyệt khuôn mặt**.
5. **Giảng viên:** đồng bộ buổi học trên desktop để bắt đầu nhận diện. Có thể đóng buổi, xem kết quả hoặc tải báo cáo Excel từ web.
6. Sinh viên theo dõi kết quả trong mục **Lịch sử điểm danh**.

Nếu desktop nhận ra sinh viên có hồ sơ nhưng chưa thuộc lớp, giảng viên có thể duyệt yêu cầu thêm sinh viên trên web. Yêu cầu này cần được duyệt trước khi ghi danh/điểm danh.

## Lưu ý

- Các model YuNet, SFace và MiniFASNet được tải và kiểm tra checksum tự động khi cần; lần chạy đầu cần có kết nối Internet. Nếu thiếu model chống giả mạo hoặc model không tải/inference được, ứng dụng từ chối thao tác cần kiểm tra chống giả mạo.
- Hãy giữ an toàn file `.env` và dữ liệu trong database/thư mục `uploads/`; chúng có thể chứa thông tin người dùng và ảnh khuôn mặt.
- Tài khoản admin mặc định và cấu hình hiện tại chỉ phù hợp chạy thử trên môi trường tin cậy. Không triển khai máy chủ công khai trước khi thay đổi thông tin bảo mật và cấu hình triển khai phù hợp.

## Cấu trúc chính

```text
backend/                  API FastAPI và xử lý dữ liệu
desktop/                  Ứng dụng desktop, camera và AI chạy tại máy
web/index.html            Giao diện web
models/                   Model AI (được tải tự động khi cần)
uploads/                  Ảnh khuôn mặt và ảnh log (tạo khi chạy)
requirements.txt          Thư viện Python
.env.example              Mẫu cấu hình database
```
