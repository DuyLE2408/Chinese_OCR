# TV1: Dữ liệu và baseline (PP-OCRv6 gốc)

Phần việc của TV1: chuẩn bị dữ liệu dòng chữ, kiểm tra cách chia tập, chốt checkpoint PP-OCRv6 gốc và chạy baseline nhận dạng (recognition) trên tập test R/H.

## 1. Tóm tắt

- Dữ liệu: M5HisDoc, hai tập **R** (Regular) và **H** (Hard). Chia theo trang: train 2000, val 1000, test 1000 trang. Các tập không giao nhau, và mỗi trang có ở cả R lẫn H trong cùng một tập.
- Ảnh dòng cắt từ tọa độ nhãn bằng `crop_lines.py`. Tổng 403.810 mẫu hợp lệ (R + H).
- Baseline: `PP-OCRv6_medium_rec` (checkpoint gốc, chưa fine-tune), chạy trên **GPU Tesla T4** với **toàn bộ test**: 102.348 dòng (51.174 H + 51.174 R).
- Kết quả: AR **77,59%** (H) và **79,41%** (R). Đây là số tính nhanh, số chính thức do TV3 tính bằng `evaluate_ar.py`.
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
mkdir -p lines/val_test
unzip -q lines_train.zip    -d .        # zip đã chứa sẵn đường dẫn lines/train/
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
{"sample_id": "R_image_2000_004", "subset": "R", "page_id": "image_2000", "line_id": "004", "pred": "..."}
```

Dự đoán rỗng vẫn được giữ lại. File do `run_baseline.py` ghi có thêm `score`, và thêm `error` nếu lỗi đọc ảnh.

**Xoay dòng dọc:** khi nạp ảnh, nếu `cao / rộng >= 1,5` thì xoay 90 độ ngược chiều kim đồng hồ (`cv2.ROTATE_90_COUNTERCLOCKWISE`). Ảnh trên đĩa vẫn giữ nguyên chiều dọc. Quy tắc này dùng **chung cho baseline, huấn luyện của TV2 và chấm của TV3**. Cách chọn (trên 500 dòng ngẫu nhiên của tập val, không dùng test), lưu trong `calibration.json`:

| Cách xoay | CER | Khớp cả dòng | Thời gian |
|---|---|---|---|
| không xoay | 0,9836 | 8,2% | 165,0 giây |
| `ccw` (ngược chiều kim đồng hồ) | **0,2140** | **26,0%** | 767,8 giây |
| `cw` (cùng chiều kim đồng hồ) | 0,9808 | 4,0% | 778,4 giây |

**Phạm vi đánh giá:** toàn bộ test trong `manifest_test.jsonl` (102.348 dòng). Mô hình của TV2 chạy trên đúng các dòng này, TV3 chấm và kiểm tra độ đủ mẫu theo file này. `01_data/test_ids.txt` liệt kê 1.000 trang test cho mỗi tập H, R.

**Cách tính AR:** `AR (%) = 100 × [1 − (S + D + I) / N]`, với S + D + I là khoảng cách Levenshtein và N là số ký tự nhãn, cộng dồn trên toàn bộ dòng của từng tập. Số ở mục 5 tính trên chuỗi gốc, không bỏ `#`, không chuẩn hóa. TV3 cần đối chiếu cách chuẩn hóa và tổng hợp với mục 4.2 của bài báo M5HisDoc.

## 5. Baseline

| Mục | Giá trị |
|---|---|
| Mô hình | `PP-OCRv6_medium_rec` (checkpoint gốc, tự tải bởi `paddleocr`) |
| Thư viện | `paddleocr 3.8.0`, `paddlepaddle-gpu 3.3.1` (CUDA 12.6), `opencv 4.10.0`, `torch 2.14.1+cu130`, `nvidia-nccl-cu12 2.32.7` |
| Môi trường | Google Colab, GPU Tesla T4, Python 3.13 |
| Tiền xử lý | `rotate: ccw`, ngưỡng cao/rộng 1,5 |
| Suy luận | `batch_size: 32`, chỉ nhận dạng trên ảnh dòng đã cắt (không chạy phát hiện chữ) |
| Số dòng | 102.348 (toàn bộ test), 0 lỗi |
| Tốc độ | khoảng 45,6 dòng/giây |

| Tập | Số dòng | AR |
|---|---|---|
| H | 51.174 | 77,59% |
| R | 51.174 | 79,41% |

Có 780 dự đoán rỗng (0,76%), chưa tìm nguyên nhân. Quan sát ban đầu (từ lần chạy thử trên mẫu) để TV3 phân tích lỗi: ở vài mẫu mô hình nhầm chữ gần giống hình (ví dụ 曰 thành 日) hoặc thay chữ dị thể hiếm bằng chữ phổ thông (ví dụ 𮊸 thành 習, 𢿙 thành 數), có thể do bảng ký tự của mô hình gốc.

## 6. Tái lập từng bước

Các bước dưới chạy trong Colab với runtime GPU, từ thư mục gốc của repo. Các đường dẫn trong `02_code/configs/baseline_config.yaml` là của Colab/Drive, sửa theo máy của bạn.

```bash
# 0) Đã có file zip ảnh dòng: giải nén như mục 2 và bỏ qua bước 1.

# 1) Cắt ảnh dòng từ dữ liệu gốc (không dùng --rotate, việc xoay làm lúc nạp ảnh)
D=<thư mục M5HisDoc>
for s in "hard H" "regular R"; do
  set -- $s
  python 02_code/crop_lines.py --root $D/M5HisDoc_$1 --name $2 --out lines/train --ids $D/split_train.txt
  python 02_code/crop_lines.py --root $D/M5HisDoc_$1 --name $2 --out lines/val_test/lines/val --ids $D/split_val.txt
  python 02_code/crop_lines.py --root $D/M5HisDoc_$1 --name $2 --out lines/val_test/lines/test --ids $D/split_test.txt
done

# 2) Kiểm tra chia tập và tạo manifest
python 02_code/prepare_data.py --data-root $D --lines-root lines --out manifests --paddle

# 3) Cài thư viện (bản GPU)
pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install paddleocr==3.8.0 pyyaml
pip install -U nvidia-nccl-cu12   # sửa lỗi import torch: undefined symbol ncclCommResume
# pip sẽ cảnh báo xung đột phiên bản nccl với paddlepaddle-gpu; lần chạy này vẫn chạy được

# 4) Chọn cách xoay trên val (không dùng test), rồi ghi kết quả vào `rotate:` trong config
python 02_code/run_baseline.py --config 02_code/configs/baseline_config.yaml --calibrate

# 5) Chạy baseline trên toàn bộ test (bị ngắt thì chạy lại, dòng đã xong được bỏ qua)
python 02_code/run_baseline.py --config 02_code/configs/baseline_config.yaml
#    -> ppocrv6_baseline_full.jsonl và .meta.json
```

Kiểm tra đủ mẫu, rồi tạo file nộp và `test_ids.txt` (sửa `P` theo nơi lưu):

```python
import json
P = "/content/drive/MyDrive/M5HisDoc_manifests/"
load = lambda f: [json.loads(l) for l in open(P + f, encoding="utf-8")]
ref, rows = load("manifest_test.jsonl"), load("ppocrv6_baseline_full.jsonl")
pred = {r["sample_id"]: r for r in rows}
ids = {r["sample_id"] for r in ref}
assert len(rows) == len(pred) and set(pred) == ids, "trùng, thiếu hoặc thừa mẫu"
assert not any("error" in r for r in rows), "có mẫu lỗi"

with open(P + "ppocrv6_baseline.jsonl", "w", encoding="utf-8") as f:
    for r in ref:
        out = {k: r[k] for k in ("sample_id", "subset", "page_id", "line_id")}
        out["pred"] = pred[r["sample_id"]]["pred"]
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
with open(P + "test_ids.txt", "w", encoding="utf-8") as f:
    for subset, page in sorted({(r["subset"], r["page_id"]) for r in ref}):
        f.write(f"{subset}\t{page}\n")
```

## 7. Thời gian thực hiện (để nhóm điều chỉnh tỷ lệ công việc)

| Việc | Thời gian |
|---|---|
| Sao chép dữ liệu từ Drive sang Colab | khoảng 25 phút |
| Cắt ảnh dòng train (R và H) trong Colab | khoảng 1 giờ |
| Kiểm tra và tạo manifest (`prepare_data.py`) | xem dòng cuối của `split_check.txt` |
| Chọn cách xoay trên 500 dòng val | khoảng 28,5 phút (1.711 giây cho 3 cách) |
| Chạy thử baseline trên mẫu 4.000 dòng (CPU) | khoảng 96 phút |
| Chạy baseline toàn bộ test 102.348 dòng (GPU T4) | khoảng 37 phút |

Nên dùng GPU: trên CPU, toàn bộ test ước tính mất khoảng 41 giờ.

## 8. Hạn chế và việc cần thống nhất

1. **Ký tự `#`:** không có trong `char_dict.txt`, nhiều khả năng đánh dấu chữ không đọc được. TV3 cần chọn giữ nguyên hay bỏ `#` khỏi cả nhãn và dự đoán khi chấm, và áp dụng giống nhau cho mọi phương pháp.
2. **Cỡ mô hình:** baseline dùng `medium`. TV2 cần fine-tune hoặc tăng cường dữ liệu trên **cùng cỡ** để so sánh công bằng.
3. **Dòng dọc:** mọi đoạn mã nạp ảnh (huấn luyện, suy luận, chấm) phải áp dụng đúng quy tắc xoay ở mục 4. File `paddle_*.txt` trỏ tới ảnh dọc chưa xoay.
4. **Rò rỉ có thể có:** test và một phần train xen kẽ trong dải `image_2000` đến `image_3999`. Nếu các trang số liền nhau thuộc cùng một tài liệu thì có thể có rò rỉ nhẹ giữa train và test. Chưa kiểm chứng.
5. Fine-tune trên CPU không thực tế, TV2 cần GPU hoặc chọn hướng tăng cường dữ liệu với số bước huấn luyện nhỏ.

## 9. Danh sách bàn giao của TV1

| Sản phẩm | File |
|---|---|
| Mã chuẩn bị dữ liệu | `02_code/prepare_data.py` (và `crop_lines.py` để cắt dòng) |
| Manifest và ảnh dòng | `manifest_*.jsonl`, `paddle_*.txt` (Drive); ảnh dòng ở hai file zip (Drive) |
| Cấu hình chạy baseline | `02_code/configs/baseline_config.yaml`, `02_code/run_baseline.py` |
| Kết quả baseline | `03_predictions/ppocrv6_baseline.jsonl` (kèm `.meta.json`), `01_data/test_ids.txt` |
| Bằng chứng kiểm tra | `04_results/split_check.txt`, `calibration.json`, `skipped.jsonl` |
| Hướng dẫn tái lập | file này |
