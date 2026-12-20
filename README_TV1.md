# TV1: Dữ liệu và baseline (PP-OCRv6 gốc)

Phần việc của TV1: chuẩn bị dữ liệu dòng chữ, kiểm tra cách chia tập, chốt checkpoint PP-OCRv6 gốc và chạy baseline nhận dạng (recognition) trên tập test R/H.

## 1. Tóm tắt

- Dữ liệu: M5HisDoc, hai tập **R** (Regular) và **H** (Hard). Chia theo trang: train 2000, val 1000, test 1000 trang. Các tập không giao nhau, và mỗi trang có ở cả R lẫn H trong cùng một tập.
- Ảnh dòng cắt từ tọa độ nhãn bằng `crop_lines.py`. Tổng 403.810 mẫu hợp lệ (R + H).
- Baseline: `PP-OCRv6_medium_rec` (checkpoint gốc, chưa fine-tune), chạy trên **CPU**, nên chỉ chạy trên **mẫu cố định 4.000 dòng** của test (2.000 R + 2.000 H, cùng bộ dòng). Chạy toàn bộ test trên CPU này ước tính khoảng 41 giờ.
- Kết quả trên mẫu: CER 0,2210 (R) và 0,2398 (H). Số này kiểm nhanh, số chính thức do TV3 tính.
- **Quy tắc bắt buộc cho cả nhóm:** ảnh dòng là ảnh dọc, phải xoay 90 độ ngược chiều kim đồng hồ (`ccw`) khi cao/rộng >= 1,5 trước khi đưa vào mô hình (xem mục 4).

## 2. Dữ liệu lớn nằm ở đâu (không có trong repo)

| Thứ | Vị trí |
|---|---|
| Ảnh dòng train (`lines_train.zip`, khoảng 12 GB) | `<DÁN LINK DRIVE>` |
| Ảnh dòng val + test (`lines_val_test.zip`, khoảng 11 GB) | `<DÁN LINK DRIVE>` |
| Manifest và file định dạng PaddleOCR (`manifest_*.jsonl`, `paddle_*.txt`) | `<DÁN LINK DRIVE>` |

Giải nén để có đúng cấu trúc sau (đường dẫn ảnh trong manifest tính từ thư mục `lines`):

```
lines/
  train/{H,R}/images/...          <- từ lines_train.zip
  val_test/lines/{val,test}/{H,R}/images/...   <- từ lines_val_test.zip
```

```bash
mkdir -p lines/train lines/val_test
unzip -q lines_train.zip    -d lines/train
unzip -q lines_val_test.zip -d lines/val_test
```

## 3. Số liệu dữ liệu

| Tập | Số trang | Số dòng mỗi R / H |
|---|---|---|
| train | 2000 | 101.366 |
| val | 1000 | 49.365 |
| test | 1000 | 51.174 |

- R và H có cùng số dòng ở mọi tập. Tổng mẫu hợp lệ: 403.810.
- 14 mẫu bị loại (xem `skipped.jsonl`): 4 nhãn rỗng, 10 nhãn `###` (vùng bỏ qua kiểu ICDAR).
- Chia tập: `split_train.txt`, `split_val.txt`, `split_test.txt` (val là `image_1000` đến `image_1999`; test và phần còn lại của train xen kẽ trong `image_2000` đến `image_3999`). Báo cáo kiểm tra đầy đủ: `split_check.txt`.
- Ảnh dòng **dọc**: khoảng 89% đến 97% ảnh (mẫu 2000 ảnh, theo từng tập và R/H) có cao > rộng.
- Ký tự nằm ngoài `char_dict.txt`: chỉ có `#` (0,211% tổng ký tự ở train, 0,205% ở val, 0,138% ở test).

## 4. Quy ước chung

**Manifest** `manifest_{train,val,test}.jsonl`, mỗi dòng một mẫu:

```json
{"sample_id": "R_image_2000_004", "image": "val_test/lines/test/R/images/image_2000_004.png",
 "label": "...", "subset": "R", "split": "test", "page_id": "image_2000", "line_id": "004"}
```

- `sample_id = <R|H>_<page_id>_<line_id>`, duy nhất và ổn định. `line_id` là số thứ tự dòng trong file nhãn của trang.
- `image` là đường dẫn tương đối so với thư mục `lines`.

**File dự đoán** (định dạng thống nhất cho mọi phương pháp), mỗi dòng:

```json
{"sample_id": "R_image_2000_004", "pred": "...", "score": 0.94}
```

Nếu có lỗi đọc ảnh, dòng đó thêm trường `"error"`.

**Xoay dòng dọc:** khi nạp ảnh, nếu `cao / rộng >= 1,5` thì xoay 90 độ ngược chiều kim đồng hồ (`cv2.ROTATE_90_COUNTERCLOCKWISE`). Ảnh trên đĩa vẫn giữ nguyên chiều dọc. Quy tắc này dùng **chung cho baseline, huấn luyện của TV2 và chấm của TV3**. Cách chọn (trên 500 dòng ngẫu nhiên của tập val, không dùng test), lưu trong `calibration.json`:

| Cách xoay | CER | Khớp cả dòng | Thời gian |
|---|---|---|---|
| không xoay | 0,9836 | 8,2% | 165,0 giây |
| `ccw` (ngược chiều kim đồng hồ) | **0,2140** | **26,0%** | 767,8 giây |
| `cw` (cùng chiều kim đồng hồ) | 0,9808 | 4,0% | 778,4 giây |

**Mẫu cố định của baseline:** 2.000 khóa `(page_id, line_id)` chọn ngẫu nhiên (seed 0) từ test, dùng chung cho R và H (so sánh theo cặp). Danh sách nằm ở `ppocrv6_baseline_sample_manifest.jsonl` (có nhãn) hoặc `baseline_sample_ids.txt` (chỉ có `sample_id`, 4.000 dòng). **TV3 chỉ chấm và kiểm tra độ đủ mẫu trên các mẫu này.** Mô hình của TV2 cũng cần chạy trên đúng bộ mẫu này để so sánh công bằng.

**Cách tính CER** (kiểm nhanh): tổng khoảng cách Levenshtein chia tổng số ký tự nhãn, tính trên chuỗi gốc, không bỏ `#`, không chuẩn hóa.

## 5. Baseline

| Mục | Giá trị |
|---|---|
| Mô hình | `PP-OCRv6_medium_rec` (checkpoint gốc, tự tải bởi `paddleocr`) |
| Thư viện | `paddleocr 3.8.0`, `paddlepaddle 3.3.1` (CPU), `opencv 4.10.0` |
| Môi trường | Google Colab, CPU, Python 3.13 |
| Tiền xử lý | `rotate: ccw`, ngưỡng cao/rộng 1,5 |
| Suy luận | `batch_size: 32`, chỉ nhận dạng trên ảnh dòng đã cắt (không chạy phát hiện chữ) |
| Mẫu | 4.000 dòng (2.000 R + 2.000 H), 0 lỗi |
| Tốc độ | khoảng 0,7 dòng/giây (5.765,7 giây cho 4.000 dòng, tức khoảng 96 phút) |

Kết quả trên mẫu (kiểm nhanh):

| Tập | Số dòng | CER | Khớp cả dòng |
|---|---|---|---|
| R | 2.000 | 0,2210 | 26,15% |
| H | 2.000 | 0,2398 | 24,60% |

Quan sát ban đầu để TV3 phân tích lỗi: 56 trong 4.000 dự đoán rỗng (1,4%, chưa tìm nguyên nhân); ở vài mẫu mô hình nhầm chữ gần giống hình (ví dụ 曰 thành 日) hoặc thay chữ dị thể hiếm bằng chữ phổ thông (ví dụ 𮊸 thành 習, 𢿙 thành 數), nhiều khả năng do bảng ký tự có sẵn của mô hình gốc.

## 6. Tái lập từng bước

Các bước dưới chạy trong Colab (đường dẫn Drive chỉ là ví dụ, sửa theo máy của bạn; trong `02_code/configs/baseline_config.yaml` các đường dẫn cũng là của Colab).

```bash
# 0) Giải nén ảnh dòng như ở mục 2

# 1) Kiểm tra chia tập và tạo manifest
python 02_code/prepare_data.py --data-root <thư mục M5HisDoc> --lines-root lines \
       --out manifests --paddle
#    -> manifests/manifest_*.jsonl, paddle_*.txt, skipped.jsonl, split_check.txt

# 2) Cài thư viện (bản đã dùng)
pip install paddlepaddle==3.3.1 paddleocr==3.8.0 pyyaml

# 3) Chọn cách xoay trên val (không dùng test). In CER của 3 cách, ghi calibration.json
python 02_code/run_baseline.py --config 02_code/configs/baseline_config.yaml --calibrate
#    rồi sửa dòng `rotate:` trong config theo kết quả (đã chọn: ccw)

# 4) Chạy baseline trên mẫu test (chạy lại được nếu bị ngắt: mẫu đã xong sẽ được bỏ qua)
python 02_code/run_baseline.py --config 02_code/configs/baseline_config.yaml
#    -> ppocrv6_baseline.jsonl, ppocrv6_baseline.jsonl.meta.json,
#       ppocrv6_baseline_sample_manifest.jsonl
```

Kiểm tra file dự đoán đủ mẫu (kết quả đã có: 4000 dự đoán, 4000 mẫu cần có, 0 trùng, 0 thiếu, 0 thừa, 0 lỗi):

```python
import json
pred = [json.loads(l)["sample_id"] for l in open("ppocrv6_baseline.jsonl", encoding="utf-8")]
ref  = [json.loads(l)["sample_id"] for l in open("ppocrv6_baseline_sample_manifest.jsonl", encoding="utf-8")]
print(len(pred), len(ref), len(pred) - len(set(pred)), len(set(ref) - set(pred)), len(set(pred) - set(ref)))
```

Muốn chạy toàn bộ test (cần GPU hoặc khoảng 41 giờ CPU): đặt `sample_per_subset: 0` trong config rồi chạy lại ở bước 4. Các mẫu đã có sẽ được bỏ qua.

## 7. Thời gian thực hiện (để nhóm điều chỉnh tỷ lệ công việc)

| Việc | Thời gian |
|---|---|
| Sao chép dữ liệu từ Drive sang Colab | khoảng 25 phút |
| Cắt ảnh dòng train (R và H) trong Colab | khoảng 1 giờ |
| Kiểm tra và tạo manifest (`prepare_data.py`) | xem dòng cuối của `split_check.txt` |
| Chọn cách xoay trên 500 dòng val | khoảng 28,5 phút (1.711 giây cho 3 cách) |
| Chạy baseline 4.000 dòng (CPU) | khoảng 96 phút |
| Ước tính nếu chạy toàn bộ test 102.348 dòng trên CPU | khoảng 41 giờ |

Việc nặng nhất của TV1 là chạy baseline trên CPU. Nếu cần chạy toàn bộ test, nên dùng GPU.

## 8. Hạn chế và việc cần thống nhất

1. **Baseline chạy trên mẫu, không phải toàn bộ test**, do giới hạn CPU. Cần cả nhóm (và giảng viên nếu cần) đồng ý, hoặc chạy bổ sung toàn bộ test khi có GPU.
2. **Ký tự `#`:** không có trong `char_dict.txt`, nhiều khả năng đánh dấu chữ không đọc được. TV3 cần chọn giữ nguyên hay bỏ `#` khỏi cả nhãn và dự đoán khi chấm, và áp dụng giống nhau cho mọi phương pháp.
3. **Cỡ mô hình:** baseline dùng `medium`. TV2 cần fine-tune hoặc tăng cường dữ liệu trên **cùng cỡ** để so sánh công bằng.
4. **Dòng dọc:** mọi đoạn mã nạp ảnh (huấn luyện, suy luận, chấm) phải áp dụng đúng quy tắc xoay ở mục 4. File `paddle_*.txt` trỏ tới ảnh dọc chưa xoay.
5. **Rò rỉ có thể có:** test và một phần train xen kẽ trong dải `image_2000` đến `image_3999`. Nếu các trang số liền nhau thuộc cùng một tài liệu thì có thể có rò rỉ nhẹ giữa train và test. Chưa kiểm chứng.
6. Fine-tune trên CPU không thực tế, TV2 cần GPU hoặc chọn hướng tăng cường dữ liệu với số bước huấn luyện nhỏ.

## 9. Danh sách bàn giao của TV1

| Sản phẩm | File |
|---|---|
| Mã chuẩn bị dữ liệu | `02_code/prepare_data.py` (và `crop_lines.py` để cắt dòng) |
| Manifest và ảnh dòng | `manifest_*.jsonl`, `paddle_*.txt`, `skipped.jsonl` (Drive); ảnh dòng ở hai file zip (Drive) |
| Cấu hình chạy baseline | `02_code/configs/baseline_config.yaml`, `02_code/run_baseline.py` |
| Kết quả baseline | `03_predictions/ppocrv6_baseline.jsonl` (kèm `.meta.json`, danh sách mẫu) |
| Bằng chứng kiểm tra | `04_results/.../split_check.txt`, `calibration.json` |
| Hướng dẫn tái lập | file này |
