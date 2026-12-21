# Báo cáo khảo sát các model khuôn mặt

**Ngày lập:** 21/12/2026  
**Mục tiêu:** So sánh Detection, Recognition và Anti-Spoofing trên đúng dataset cục bộ của dự án, trong cùng điều kiện CPU.

## 1. Tóm tắt kết quả

| Nhóm | Kết quả nổi bật trên lượt khảo sát này |
|---|---|
| Detection | YuNet bắt được 42/42 ảnh, trung bình 47.64 ms/ảnh và model 0.222 MB. Đây là lựa chọn cân bằng tốt nhất cho máy CPU trong bộ thử này. |
| Recognition | FaceNet có accuracy cao nhất (96.3%) nhưng nhận nhầm 1/2 ảnh unknown (FAR 50%). SFace đạt 92.6%, không nhận nhầm 2 ảnh unknown trong bộ thử và chạy trực tiếp bằng OpenCV/ONNX. |
| Anti-Spoofing | MiniFASNetV1SE có ACER thấp nhất (1.85%) trên bộ thử: không nhận nhầm ảnh spoof nào trong 8 ảnh và từ chối nhầm 1/27 ảnh thật. |
| Giới hạn | Dataset nhỏ; chỉ có 1 ảnh đeo kính; detection không có bounding-box ground truth. Các tỷ lệ trên chỉ là kết quả pilot, không phải chứng nhận độ chính xác thực tế. |

### Các tệp kết quả máy đọc được

- [Detection](./face_candidate_survey_detection.json)
- [Recognition](./face_candidate_survey_recognition.json)
- [Anti-Spoofing](./face_candidate_survey_antispoof.json)

Các JSON lưu số liệu tổng hợp, cấu hình chạy và kích thước weights; không lưu ảnh đầu vào hoặc embedding của người tham gia.

## 2. Dataset và điều kiện chạy

Benchmark đọc ảnh trực tiếp từ ba thư mục:

| Thư mục | Số ảnh | Cách sử dụng |
|---|---:|---|
| `dataset/gallery` | 7 | Ảnh mẫu đăng ký; có 7 thư mục danh tính, hiện mỗi danh tính có một ảnh. |
| `dataset/probe_real` | 27 | Ảnh probe thật dùng cho recognition và Anti-Spoofing. Trong đó có 25 ảnh danh tính đã đăng ký và 2 ảnh thuộc thư mục `unknown`. |
| `dataset/probe_spoof` | 8 | Ảnh giả mạo dùng cho Anti-Spoofing. |
| **Tổng** | **42** | Detection chạy qua cả 42 ảnh. |

Điều kiện được ghi trong trường `protocol` của từng JSON:

- Máy chạy Windows, CPU được Python báo là `AMD64 Family 25 Model 80 Stepping 0`, 12 logical CPU; tắt CUDA và giới hạn số luồng tính toán để chạy CPU.
- Ảnh được thu nhỏ đồng nhất để cạnh dài tối đa 1280 px. Có thể tắt giới hạn bằng `--max-side 0`.
- Recognition và Anti-Spoofing dùng YuNet làm detector chung để so sánh recognizer/model với cùng đầu vào. DeepPixBiS có thêm MTCNN bên trong runner của chính nó để tìm/crop mặt.
- Cache weights được đặt tại `D:\face_attendance\temp\benchmark-cache`.
- Mỗi JSON là kết quả của một lượt chạy. Recognition đã được chạy lại sau khi chuyển cache sang ổ D; số đo Detection và Anti-Spoofing là từ lượt chạy trước khi chuyển cache. Việc chuyển vị trí cache không thay đổi công thức đo, nhưng thời gian các lượt chạy có thể dao động theo tải máy.

### Cách đọc các chỉ số

- **Detection rate / coverage:** số ảnh mà detector tìm thấy ít nhất một mặt chia cho tổng ảnh trong nhóm. Do dataset không có bounding-box chuẩn, đây **không phải** recall, precision hay IoU.
- **Accuracy (Recognition):** số probe được xử lý đúng (đúng danh tính hoặc từ chối đúng ảnh unknown) chia cho tổng probe.
- **FAR:** tỷ lệ ảnh unknown bị chấp nhận là một danh tính đã đăng ký.
- **FRR:** tỷ lệ ảnh của danh tính đã đăng ký bị từ chối.
- **Known misidentification rate:** tỷ lệ ảnh người đã biết bị gán sang *sai* danh tính. Đây là lỗi khác với từ chối, nên được báo riêng; cả hai đều làm giảm accuracy.
- **APCER:** tỷ lệ ảnh spoof bị phân loại là thật.
- **BPCER:** tỷ lệ ảnh thật bị phân loại là spoof.
- **ACER:** trung bình của APCER và BPCER.
- **Latency:** `mean_ms`, `median_ms`, `p95_ms` là thời gian trung bình, trung vị và phân vị 95. Latency model/inference khác latency pipeline: pipeline cộng cả bước detector và các bước xử lý tương ứng.

## 3. Kết quả chi tiết

### 3.1 Detection

| Model | Tổng ảnh | Ảnh nghiêng | Ảnh đeo kính | Mean detect (ms/ảnh) | Model (MB) | Chạy trực tiếp OpenCV/ONNX |
|---|---:|---:|---:|---:|---:|---|
| YuNet | 42/42 (100%) | 14/14 (100%) | 1/1 (100%) | 47.64 | 0.222 | Có |
| Haar Cascade | 36/42 (85.7%) | 9/14 (64.3%) | 1/1 (100%) | 140.90 | 0.919 | Có, OpenCV |
| MTCNN | 41/42 (97.6%) | 14/14 (100%) | 1/1 (100%) | 169.36 | 1.899 | Không; cần PyTorch CPU |
| RetinaFace | 41/42 (97.6%) | 14/14 (100%) | 1/1 (100%) | 2693.09 | 112.657 | Không; dùng TensorFlow CPU |

**Nhận xét:** YuNet vừa đạt coverage cao nhất trong bộ thử, vừa có latency và kích thước thấp. Haar rất gọn nhưng bỏ sót nhiều ảnh nghiêng. MTCNN chỉ bỏ sót một ảnh nhưng chậm hơn YuNet. RetinaFace có coverage tương tự MTCNN nhưng trung bình khoảng 2.69 giây/ảnh trên máy CPU này nên không phù hợp nếu cần xử lý camera gần thời gian thực.

Phân nhóm `tilted` và `glasses` được suy ra từ tên ảnh có chứa từ khóa tương ứng, không phải nhãn do người gán độc lập. Nhóm kính chỉ có một ảnh nên kết quả 1/1 chưa đủ để kết luận khả năng xử lý kính nói chung.

### 3.2 Recognition

Mỗi ứng viên được so bằng cả Cosine Similarity và Euclid trên embedding đã L2-normalize. Trong lần chạy này, hai phép đo cho cùng kết quả phân loại ở từng model.

| Model | Accuracy | FAR (unknown) | FRR (known) | Gán sai danh tính (known) | Mean embedding (ms) | Mean pipeline (ms/probe) | Model (MB) | OpenCV/ONNX trực tiếp |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| SFace | 92.6% | 0/2 (0%) | 2/25 (8%) | 0/25 (0%) | 14.93 | 46.32 | 36.904 | Có |
| FaceNet | 96.3% | 1/2 (50%) | 0/25 (0%) | 0/25 (0%) | 42.55 | 73.71 | 106.715 | Không; PyTorch CPU |
| VGG-Face | 88.9% | 0/2 (0%) | 0/25 (0%) | 3/25 (12%) | 488.77 | 517.83 | 553.152 | Không; DeepFace backend |
| ArcFace | 77.8% | 1/2 (50%) | 4/25 (16%) | 1/25 (4%) | 77.27 | 106.45 | 130.434 | Không; DeepFace backend |

**Ngưỡng được dùng:** cosine tối thiểu `0.363`; khoảng cách Euclid tối đa `1.128`. Đây là cặp ngưỡng tham chiếu SFace, được giữ cố định giữa các model chứ không tối ưu riêng cho từng model trên tập probe.

Vì embedding được chuẩn hóa L2, Cosine và Euclid có quan hệ đơn điệu: `||u-v||² = 2 - 2·cos(u,v)`. Với cặp ngưỡng đã chọn, các quyết định trong bộ dữ liệu này trùng nhau. Điều đó không chứng minh hai phép đo luôn tương đương với mọi threshold hoặc mọi dữ liệu.

**Cách diễn giải quan trọng:** FAR của FaceNet và ArcFace bằng 50% là do mỗi model nhận nhầm **1 trong 2** ảnh unknown. Mẫu số rất nhỏ, nên chỉ một ảnh đã làm tỷ lệ thay đổi mạnh. VGG-Face có FAR/FRR bằng 0 nhưng vẫn gán sai 3/25 ảnh known sang người khác; vì vậy phải xem thêm `known_misidentification_rate`, không chỉ FAR và FRR. FaceNet đứng đầu về accuracy ở lần đo này nhưng chưa thể kết luận là an toàn nhất cho điểm danh khi FAR trên unknown cao.

### 3.3 Anti-Spoofing

Ngưỡng cố định là real-confidence `0.5` trở lên thì kết luận là ảnh thật. Mẫu số là 8 ảnh spoof và 27 ảnh thật.

| Model | APCER (spoof bị nhận là thật) | BPCER (ảnh thật bị chặn) | ACER | Mean model (ms) | Mean pipeline (ms/ảnh) | Model (MB) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---|
| MiniFASNetV2 | 2/8 (25.0%) | 1/27 (3.7%) | 14.35% | 1.16 | 40.59 | 1.663 | ONNX Runtime CPU |
| MiniFASNetV1SE | 0/8 (0%) | 1/27 (3.7%) | 1.85% | 1.33 | 41.35 | 1.662 | ONNX Runtime CPU |
| DeepPixBiS | 0/8 (0%) | 25/27 (92.6%) | 46.30% | 39.44 | 362.69 | 5.558 | PyTorch CPU |

**Nhận xét:** MiniFASNetV1SE có ACER thấp nhất trong bộ thử, gần như cùng kích thước và tốc độ model với V2. DeepPixBiS không nhận nhầm ảnh spoof nào trong 8 ảnh nhưng từ chối nhầm 25/27 ảnh thật; do đó BPCER và ACER cao. Đây là kết quả tại threshold 0.5, không phải threshold đã hiệu chỉnh riêng cho dataset.

> Một standalone pilot khác nằm trong `scripts/antispoof_dataset_benchmark.py` có chế độ tải mẫu CelebA-Spoof, chia validation/test và chọn threshold trên validation. Các số trong bảng và JSON Anti-Spoofing phía trên **không** đến từ standalone online pilot đó; script `benchmark_antispoof.py` dùng dataset cục bộ và gọi chung engine trong `benchmark_face_candidates.py`.

## 4. Cách benchmark được triển khai

### 4.1 Ba script chạy riêng

Ba file entry point rất mỏng:

- [`scripts/benchmark_detection.py`](./scripts/benchmark_detection.py) gọi `main("detection")`.
- [`scripts/benchmark_recognition.py`](./scripts/benchmark_recognition.py) gọi `main("recognition")`.
- [`scripts/benchmark_antispoof.py`](./scripts/benchmark_antispoof.py) gọi `main("anti-spoof")`.

Phần tính toán dùng chung nằm trong [`scripts/benchmark_face_candidates.py`](./scripts/benchmark_face_candidates.py). Nhờ vậy, cách đọc dataset, resize ảnh, đo thời gian và ghi JSON không bị viết lại khác nhau trong từng entry point.

### 4.2 Nạp dataset và ảnh

`load_samples()` duyệt `gallery`, `probe_real`, `probe_spoof`; danh tính lấy từ tên thư mục cha. Ảnh trong thư mục `unknown` của `probe_real` được gán identity `None`, còn ảnh trong `probe_spoof` cũng không có identity. Nhóm nghiêng/kính được nhận diện bằng từ khóa trong tên file.

`read_image()` đọc bytes bằng `np.fromfile` rồi giải mã bằng OpenCV. Cách này tương thích tốt với đường dẫn Windows có ký tự Unicode. Sau đó ảnh được thu nhỏ theo cùng quy tắc `max_side`; không ghi bản resize ra dataset.

### 4.3 Detection

Các class detector cung cấp cùng giao diện `detect(image)`, trả về bounding box và landmarks nếu có:

- `YuNetDetector`: `cv2.FaceDetectorYN`.
- `HaarDetector`: OpenCV `CascadeClassifier`.
- `MtcnnDetector`: `facenet-pytorch` trên CPU.
- `RetinaFaceDetector`: package `retina-face` trên TensorFlow CPU.

`detection_report()` chạy detector qua các ảnh, chọn box có diện tích lớn nhất cho mỗi ảnh và đánh dấu ảnh là detected nếu có ít nhất một box. Vì không có bbox ground truth, phép tính là `detected_images / images`, không đo độ khớp tọa độ bbox.

### 4.4 Recognition

1. Chạy một detector cố định — mặc định YuNet — trên ảnh gallery và probe.
2. Crop mặt. SFace dùng `alignCrop` khi có landmarks của YuNet; các model khác dùng crop vuông mở rộng quanh bbox rồi resize.
3. Mỗi recognizer trích embedding; `normalize()` chia vector cho chuẩn L2 và từ chối vector rỗng/không hữu hạn.
4. Tạo một vector đại diện cho mỗi danh tính gallery bằng trung bình embedding các ảnh của danh tính đó.
5. So từng probe với mọi vector gallery, chọn cosine lớn nhất hoặc Euclid nhỏ nhất; áp threshold để chấp nhận hoặc từ chối.
6. Đếm đúng, false accept, false reject và gán nhầm danh tính.

Đoạn rút gọn minh họa phép so khớp:

```python
cosine = float(np.dot(probe, normalize(gallery_vector)))
distance = float(np.linalg.norm(probe - normalize(gallery_vector)))

accepted_cosine = cosine >= cosine_threshold
accepted_euclidean = distance <= euclidean_threshold
```

Trong code thực tế, mỗi metric chọn danh tính tốt nhất theo chiều tương ứng trước khi áp threshold.

### 4.5 Anti-Spoofing

`antispoof_report()` sử dụng cùng các nhãn `probe_real` và `probe_spoof`. MiniFASNetV2/V1SE nhận crop quanh mặt; DeepPixBiS dùng runner riêng và tự tìm mặt bằng MTCNN. Runner trả về real-confidence, so với threshold rồi tính:

```python
APCER = spoof_scored_as_live / spoof_count
BPCER = live_scored_as_spoof / live_count
ACER = (APCER + BPCER) / 2
```

Nếu detector không tìm thấy mặt, MiniFASNet nhận điểm real-confidence 0. DeepPix chạy theo quy trình crop của runner riêng. Điều này là một phần của cách benchmark hiện tại và cần giữ nguyên khi so sánh lại.

### 4.6 Đo latency và kích thước

Timer dùng `time.perf_counter()` và đổi giây sang milliseconds. Có warm-up trước khi lấy số đo để hạn chế ảnh hưởng khởi tạo model:

```python
started = time.perf_counter()
result = model_call(image)
elapsed_ms = (time.perf_counter() - started) * 1000
```

- Detection báo thời gian detect trên ảnh.
- Recognition báo riêng thời gian embedding và pipeline `detect + embedding` trên probe.
- Anti-Spoofing báo thời gian model/inference và pipeline gồm detect cộng xử lý anti-spoof.
- `model_size` cộng dung lượng các file weights xác định được, đổi sang MiB (`bytes / 1024²`) và làm tròn 3 chữ số. Dung lượng này không bao gồm Python runtime, thư viện, CUDA hay kích thước cài đặt ứng dụng.
- Cờ `direct_opencv_or_onnx` cho biết ứng viên có thể gọi bằng OpenCV/ONNX mà không cần backend PyTorch/TensorFlow/DeepFace. “Không” không có nghĩa model không chạy được CPU; nó có nghĩa cần runtime/thư viện tương ứng.

## 5. Cách chạy lại

Chạy tại thư mục gốc `D:\face_attendance` trong PowerShell. Mặc định mỗi script chạy tất cả ứng viên của nhóm:

```powershell
python .\scripts\benchmark_detection.py --output .\face_candidate_survey_detection.json
python .\scripts\benchmark_recognition.py --output .\face_candidate_survey_recognition.json
python .\scripts\benchmark_antispoof.py --output .\face_candidate_survey_antispoof.json
```

Có thể chạy một vài ứng viên để thử nhanh:

```powershell
python .\scripts\benchmark_detection.py --detection yunet haar
python .\scripts\benchmark_recognition.py --recognition sface facenet
python .\scripts\benchmark_antispoof.py --antispoof v2 v1se
```

Các model tải lần đầu có thể cần Internet; cache được chuyển hướng đến `temp/benchmark-cache` trong workspace trên ổ D.

## 6. Giới hạn và bước tiếp theo

1. **Detection:** cần gán bbox ground truth, nhiều người/pose/ánh sáng và ảnh kính hơn để tính precision, recall, IoU và độ tin cậy theo nhóm.
2. **Recognition:** 7 danh tính hiện chỉ có 7 ảnh gallery và chỉ 2 probe unknown. Nên bổ sung nhiều danh tính unknown, ảnh đăng ký/probe độc lập và hiệu chỉnh threshold trên validation riêng; chỉ báo kết quả cuối trên test chưa dùng để chọn threshold.
3. **Anti-Spoofing:** 8 ảnh spoof chưa đủ đại diện các kiểu màn hình/in ảnh/video replay. Cần tăng dữ liệu theo loại tấn công, nguồn sáng, camera và khoảng cách.
4. **Latency:** chạy nhiều vòng trên cùng máy trong điều kiện tải ổn định; báo cả cold-start, warm latency và tổng pipeline khi ứng dụng chạy thực tế. Các kết quả hiện tại là một lượt benchmark, không phải cam kết thời gian thực.
5. **Bảo vệ dữ liệu:** không đưa ảnh khuôn mặt hoặc tên ảnh vào báo cáo chia sẻ; giữ dataset cục bộ và kiểm soát quyền truy cập phù hợp.

**Kết luận:** Với dữ liệu hiện có, YuNet là lựa chọn Detection thực dụng nhất; MiniFASNetV1SE cho kết quả Anti-Spoofing pilot tốt nhất; Recognition cần cân nhắc trade-off giữa accuracy, FAR và khả năng triển khai. Chưa nên dùng các tỷ lệ hiện tại làm cơ sở chứng nhận hoặc khẳng định hiệu năng ngoài dataset này.
