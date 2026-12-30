# Chinese_OCR

Đồ án nhận dạng chữ Hán (OCR) và đánh giá bằng độ chính xác AR (Accuracy Rate).

## Cấu trúc thư mục

```
01_data/                 dữ liệu, danh sách mẫu test, nhãn chuẩn (ground truth)
  test_ids.txt           danh sách id mẫu test chính thức (mỗi dòng một id)
  sample/                dữ liệu mẫu nhỏ để chạy thử toàn bộ luồng
02_code/configs/         mã nguồn
  evaluate_ar.py         chương trình chấm AR (format JSONL đơn giản: id/text)
  evaluate_ar_m5.py     chương trình chấm AR cho dữ liệu M5HisDoc (format thật:
                        manifest sample_id/label/subset + dự đoán sample_id/pred)
  test_evaluate_ar.py   bộ kiểm thử cho evaluate_ar.py
  test_evaluate_ar_m5.py  bộ kiểm thử cho evaluate_ar_m5.py
03_predictions/          file dự đoán của từng phương pháp (.jsonl)
04_results/              kết quả chấm: comparison.csv, chi tiết từng mẫu
```

## Định dạng dữ liệu

File dự đoán và file nhãn chuẩn đều là **JSONL**, mỗi dòng một JSON:

```json
{"id": "img_0001", "text": "中文OCR測試"}
```

- `id`: mã mẫu, phải duy nhất và khớp với `test_ids.txt`.
- `text`: văn bản nhận dạng (dự đoán) hoặc văn bản chuẩn (ground truth).

Nhãn tập H/R (tuỳ chọn) đặt trong file TSV riêng `id<TAB>H` hoặc `id<TAB>R`,
hoặc thêm trường `"split": "H"` vào dòng JSON của file ground truth.

## Chấm điểm AR

Công thức (cấp ký tự, sau khi căn chỉnh Levenshtein):

```
AR (%) = 100 × [1 − (S + D + I) / N]
```

- **S**: thay thế ký tự, **D**: bỏ sót, **I**: thêm ký tự, **N**: tổng ký tự chuẩn.
- S, D, I, N được **cộng dồn** trên toàn tập rồi mới tính AR (micro-average).

Chạy chấm:

```bash
python 02_code/configs/evaluate_ar.py \
    --gt   01_data/ground_truth.jsonl \
    --pred 03_predictions/ppocrv6_baseline.jsonl \
    --pred 03_predictions/proposed_method.jsonl \
    --test-ids 01_data/test_ids.txt \
    --splits 01_data/test_splits.tsv \
    --detail 04_results/detail.csv \
    --out    04_results/comparison.csv
```

Các tùy chọn quan trọng:

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--unicode-form NFKC\|NFC\|none` | Chuẩn hóa Unicode | NFKC (gộp full-width) |
| `--keep-whitespace` | Giữ nguyên khoảng trắng | gộp khoảng trắng thừa |
| `--ignore-case` | Không phân biệt hoa/thường | phân biệt |
| `--allow-missing-pred` | Mẫu thiếu dự đoán tính là rỗng | báo lỗi |
| `--detail <file>` | Xuất chi tiết từng mẫu (S/D/I/N/AR, ref, hyp) | không |

Kết quả `comparison.csv` có các cột:
`method, split, num_samples, S, D, I, N, AR(%), empty_gt_skipped`.

## Chạy thử với dữ liệu mẫu

```bash
python 02_code/configs/evaluate_ar.py \
    --gt 01_data/sample/ground_truth.jsonl \
    --pred 01_data/sample/pred_baseline.jsonl \
    --pred 01_data/sample/pred_proposed.jsonl \
    --test-ids 01_data/sample/test_ids.txt \
    --splits 01_data/sample/test_splits.tsv \
    --out 04_results/sample_comparison.csv \
    --detail 04_results/sample_detail.csv
```

## Chấm điểm AR (dữ liệu M5HisDoc — format thật)

Dữ liệu thật của nhóm dùng format M5HisDoc, khác format đơn giản ở trên:

```
# Ground truth = manifest M5HisDoc
{"sample_id": "H_image_2000_004", "image": "...", "label": "史记...", "subset": "H", ...}
# Dự đoán = đầu ra của run_baseline.py
{"sample_id": "H_image_2000_004", "pred": "史记...", "score": 0.938}
```

Chạy chấm (đọc nhãn H/R từ trường `subset`):

```bash
python 02_code/configs/evaluate_ar_m5.py \
    --gt   /đường/dẫn/manifest_test.jsonl \
    --pred 03_predictions/ppocrv6_baseline.jsonl \
    --pred 03_predictions/proposed_method.jsonl \
    --out  04_results/comparison.csv \
    --detail 04_results/detail.csv
```

- Mặc định chấm toàn bộ id có trong `--gt`. Muốn chấm một tập mẫu con
  (vd mẫu 4000 dòng của Thịnh), dùng `--test-ids <file>` với file là manifest
  hoặc danh sách 1 id/dòng.
- Các quy tắc chuẩn hóa, kiểm tra đầy đủ/trùng/lạ giống hệt `evaluate_ar.py`.

## Chạy bộ kiểm thử

```bash
cd 02_code/configs && python test_evaluate_ar.py && python test_evaluate_ar_m5.py
```

Tổng cộng 41 ca (25 + 16) bao gồm: dự đoán đúng hoàn toàn, sai 1 ký tự,
thiếu/thừa ký tự, dự đoán rỗng, thiếu mã mẫu, mã mẫu trùng, ground truth rỗng,
nhãn subset không hợp lệ, và các quy tắc chuẩn hóa.

## Quy tắc đánh giá đã chốt

- Giao thức A: nhận dạng từng dòng, chấm ở cấp ký tự.
- Chuẩn hóa áp dụng **giống hệt** cho ground truth và dự đoán: Unicode NFKC,
  gộp khoảng trắng thừa, phân biệt hoa/thường.
- Đánh giá trên manifest M5HisDoc: GT = trường `label`, nhãn H/R = trường `subset`,
  dự đoán = trường `pred`.
- Mẫu thiếu dự đoán: **báo lỗi** (không âm thầm bỏ qua).
- Mẫu trùng id hoặc id lạ: **báo lỗi**.
- Ground truth rỗng: loại khỏi N (tránh chia cho 0), có cảnh báo.
