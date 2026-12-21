# Pilot đánh giá mô hình chống giả mạo

## Mục tiêu và phạm vi

Đây là pilot nhỏ để khảo sát khả năng chạy và so sánh sơ bộ các mô hình, không
phải đánh giá chứng nhận, đánh giá triển khai thực tế hay kết luận tổng quát về
độ an toàn. Dữ liệu là CelebA-Spoof qua mirror
`Ar4ikov/celebA_spoof`; chỉ dùng trong phạm vi nghiên cứu phi thương mại theo
điều khoản của bộ dữ liệu. Ảnh được tải và xử lý tạm thời, không được lưu trong
báo cáo hoặc phát tán.

## Dữ liệu và protocol

- Dùng split `valid` để hiệu chỉnh ngưỡng và split `test` làm tập đánh giá độc
  lập với bước hiệu chỉnh.
- Với mỗi split, lấy 100 ảnh `live` và 100 ảnh `spoof` từ các trang ở offset
  `0, 10000, 20000, 30000, 40000`; split `test` có thêm offset `50000`.
- Seed lấy mẫu: `20261211`. Mỗi split có 200 ảnh, cân bằng 100/100.
- Báo cáo APCER, BPCER và ACER. APCER là tỷ lệ ảnh giả mạo bị nhận nhầm là
  thật; BPCER là tỷ lệ ảnh thật bị nhận nhầm là giả mạo; ACER là trung bình
  cộng của hai tỷ lệ.
- Báo cáo cả ngưỡng cố định `0.5` và ngưỡng chọn trên `valid` để giảm ACER.
  Không dùng `test` để chọn ngưỡng.
- Mirror chỉ cung cấp nhãn nhị phân `live/spoof`, không có nhãn loại tấn công;
  vì vậy không thể báo APCER theo từng loại giả mạo.

## Kết quả trên tập test

Mỗi ô metric ghi theo thứ tự **APCER / BPCER / ACER**.

| Mô hình | Ngưỡng | APCER / BPCER / ACER | Latency CPU median / p95 |
| --- | --- | --- | --- |
| MiniFASNetV2 (baseline hiện có) | 0.500000 | 36% / 10% / 23% | model 1.38 / 1.93 ms |
| MiniFASNetV2 (baseline hiện có) | 0.468859 (hiệu chỉnh) | 40% / 10% / 25% | model 1.38 / 1.93 ms |
| MiniFASNetV1SE (mô hình thay thế; **không phải V1**) | 0.500000 | 41% / 9% / 25% | model 1.45 / 2.06 ms |
| MiniFASNetV1SE (mô hình thay thế; **không phải V1**) | 0.848843 (hiệu chỉnh) | 34% / 19% / 26.5% | model 1.45 / 2.06 ms |
| DeepPixBiS (checkpoint cộng đồng; exploratory) | 0.500000 | 1% / 92% / 46.5% | model 48.95 / 58.76 ms |
| DeepPixBiS (checkpoint cộng đồng; exploratory) | 0.190766 (hiệu chỉnh) | 20% / 38% / 29% | model 48.95 / 58.76 ms |

Latency tiền xử lý trên CPU, đo riêng với forward model:

| Pipeline | Median / p95 |
| --- | --- |
| MiniFASNetV2 crop/resize | 0.45 / 0.66 ms |
| MiniFASNetV1SE crop/resize | 0.09 / 0.14 ms |
| DeepPixBiS MTCNN face detection + preprocessing | 74.51 / 204.63 ms |

Latency không phải so sánh tuyệt đối giữa các kiến trúc: DeepPixBiS chạy bằng
PyTorch và bao gồm phát hiện mặt MTCNN trong thời gian tiền xử lý; hai
MiniFASNet chạy bằng ONNX Runtime với crop từ bounding box đã có. Phần đo
DeepPixBiS không bao gồm tải ảnh từ mạng.

## Cấu hình và khả năng tái lập

- **MiniFASNetV2:** dùng ONNX hiện có của dự án, input BGR `80x80`, crop scale
  `2.7`, class `1` là `real`; SHA-256
  `b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907`.
  Mô tả pipeline tại [ANTI_SPOOFING_MODEL.md](./ANTI_SPOOFING_MODEL.md).
- **MiniFASNetV1SE:** dùng checkpoint ONNX V1SE và crop scale `4.0`; SHA-256
  `ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676`.
  Đây là biến thể thay thế, không được ghi nhận như MiniFASNetV1.
- **DeepPixBiS:** checkpoint cộng đồng 5,827,899 bytes, SHA-256
  `082681895fd8f6036d95883cc3e5407b5874d6e95d014f487b08e3e227b7ee82`.
  Nạp bằng `weights_only=True` và kiểm tra strict thành công với 238 keys.
  Dùng MTCNN (`margin=14`, `image_size=160`), sau đó resize `224x224`, chuẩn
  hóa ImageNet; score là trung bình pixel map sigmoid, theo cách tính của
  implementation công khai.

## Tự chạy lại benchmark

Từ PowerShell tại thư mục gốc repository, cài dependencies cơ bản nếu chưa có:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chạy thử nhanh 2 ảnh mỗi lớp để kiểm tra tải dữ liệu và model (kết quả mẫu nhỏ
này không dùng để kết luận):

```powershell
.\.venv\Scripts\python.exe .\scripts\antispoof_dataset_benchmark.py --models v2 v1se --samples-per-class 2 --output .\pilot-smoke.json
```

Chạy benchmark đầy đủ 100 ảnh mỗi lớp trên `valid` và `test` cho ba model:

```powershell
.\.venv\Scripts\python.exe .\scripts\antispoof_dataset_benchmark.py --models v2 v1se deeppix --samples-per-class 100 --seed 20261211 --output .\antispoof-pilot-results.json
```

V2 lấy model hiện có của dự án; V1SE và checkpoint DeepPixBiS được tải vào
cache người dùng và kiểm tra SHA-256. DeepPixBiS cần thêm `torch`, `torchvision`
và `facenet-pytorch`; các package này không nằm trong `requirements.txt` mặc
định. Nếu chưa cài chúng, chạy `--models v2 v1se`. Script chỉ prefetch tối đa
hai ảnh và xử lý ảnh trong bộ nhớ, không lưu ảnh. Nếu MTCNN gặp lỗi thiếu RAM,
script thử lại một lần với ảnh đó được thu nhỏ để cạnh dài không quá 1024 px;
score của ảnh được retry có thể chênh nhẹ so với xử lý ảnh gốc. File kết quả
JSON lưu nhãn, row ID và score từng mẫu cùng các metric tổng hợp. Dataset vẫn
chỉ được dùng theo điều khoản phi thương mại.

## Diễn giải và giới hạn

- Trong mẫu pilot này, MiniFASNetV2 có ACER thấp nhất ở ngưỡng cố định 0.5.
  Kết quả MiniFASNetV1SE gần nhưng không tốt hơn ở ngưỡng cố định. Hiệu chỉnh
  ngưỡng không cải thiện ACER của hai MiniFASNet trên tập test.
- DeepPixBiS có ACER cao và BPCER rất cao ở ngưỡng 0.5; ngưỡng hiệu chỉnh làm
  ACER giảm trên tập test nhưng vẫn không đưa mô hình này thành lựa chọn tốt
  hơn baseline trong pilot. Kết quả chỉ mang tính exploratory: nguồn checkpoint
  cộng đồng không xác minh được protocol huấn luyện; README và script trong
  nguồn mô tả dữ liệu huấn luyện không nhất quán. Pipeline MTCNN cũng khác
  pipeline crop của ứng dụng.
- MiniFASNetV2 được nguồn model ghi nhận đã đánh giá trên CelebA-Spoof; vì vậy
  kết quả trên cùng bộ dữ liệu này không phải kiểm chứng độc lập về khả năng
  tổng quát hóa ngoài miền.
- Mỗi split chỉ có 100 ảnh mỗi lớp, nên kết quả có độ phân giải 1 điểm phần
  trăm mỗi lớp và có thể dao động đáng kể. Không dùng các con số này để khẳng
  định mô hình phù hợp vận hành hay được chứng nhận.
- **CDCN chưa chạy:** chưa xác minh được checkpoint pretrained phù hợp; cần
  chọn protocol, dữ liệu và quy trình huấn luyện/đánh giá trước khi so sánh.
- **MiniFASNetV1 chính xác chưa chạy:** đã kiểm tra
  [code upstream](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/src/model_lib/MiniFASNet.py),
  nơi định nghĩa riêng `MiniFASNetV1` và `MiniFASNetV1SE`, cùng thư mục
  [checkpoint upstream](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/tree/master/resources/anti_spoof_models).
  Thư mục checkpoint công khai này chỉ có V2 và V1SE. Danh sách weights trong
  [release của Yakhyo](https://github.com/yakhyo/face-anti-spoofing/releases/tag/weights)
  cũng chỉ có V2 và V1SE. V1SE có các khối SE, nên checkpoint đó không phải
  checkpoint MiniFASNetV1 thuần. Hiện chưa xác minh được checkpoint pretrained
  V1 chính xác từ các nguồn upstream này; không dùng file bên thứ ba chỉ vì tên
  file có chữ “V1” nếu chưa xác minh kiến trúc, nguồn gốc và preprocessing.

## Kết luận pilot

Pilot xác nhận có thể chạy MiniFASNetV2, MiniFASNetV1SE và DeepPixBiS trên
cùng các mẫu test CelebA-Spoof. Kết quả chưa đủ để thay đổi baseline: giữ
MiniFASNetV2 hiện tại, xem V1SE là biến thể thay thế và DeepPixBiS là exploratory;
để CDCN và MiniFASNetV1 ở trạng thái chưa đánh giá cho đến khi có checkpoint và
protocol phù hợp. Bước tiếp theo nếu cần kết luận chắc hơn là tăng số mẫu, đánh
giá trên nguồn dữ liệu độc lập và chạy các mô hình theo preprocessing/protocol
được kiểm soát, đồng thời giữ lại các kết quả chưa chạy dưới dạng chưa chạy.
