#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_ar.py -- Chương trình chấm điểm nhận dạng văn bản (OCR) bằng độ chính xác AR.

==========================================================================
AR là gì?
==========================================================================
AR (Accuracy Rate) đo "phần trăm ký tự nhận dạng đúng" sau khi căn chỉnh
chuỗi dự đoán với chuỗi chuẩn (ground truth) bằng khoảng cách Levenshtein.

Khi căn chỉnh hai chuỗi, mỗi ký tự chuẩn rơi vào một trong các trường hợp:
    - Khớp       (đúng)          -> không tính lỗi
    - Thay thế   Substitution (S) -> dự đoán ra ký tự khác
    - Bỏ sót     Deletion     (D) -> dự đoán thiếu ký tự này
    - Thêm       Insertion    (I) -> dự đoán thừa ký tự không có trong chuẩn
N = tổng số ký tự của chuỗi chuẩn.

Công thức:
    AR (%) = 100 x [ 1 - (S + D + I) / N ]

------------------------------------------------------------
Chi tiết kỹ thuật quan trọng:
------------------------------------------------------------
1) N là tổng ký tự CHUẨN của các mẫu được chấm (không phải tổng ký tự dự đoán).
2) Mỗi mẫu được căn chỉnh riêng rồi mới CỘNG DỒN S, D, I, N của tất cả mẫu
   (micro-average), rồi mới áp công thức AR. KHÔNG lấy trung bình AR của
   từng mẫu (macro-average) -- đó là cách tính khác và cho số khác.
3) AR có thể < 0 khi dự đoán thêm quá nhiều ký tự rác (I lớn hơn N).
   Chương trình KHÔNG kẹp về 0 -- giữ nguyên để phản ánh đúng mức độ sai.
4) Khoảng trắng, dấu câu đều tính là ký tự, trừ khi quy tắc chuẩn hóa bỏ chúng.

==========================================================================
Định dạng dữ liệu đầu vào
==========================================================================
(1) File dự đoán -- JSONL, mỗi dòng một JSON:
        {"id": "img_0001", "text": "預測的文本"}
    - id   : mã mẫu, phải duy nhất và khớp với danh sách test.
    - text : văn bản nhận dạng được (có thể rỗng nếu model không đọc ra gì).

(2) File nhãn chuẩn (ground truth) -- JSONL, cùng định dạng:
        {"id": "img_0001", "text": "真正的文本"}

(3) File danh sách mẫu test chính thức (tuỳ chọn) -- mỗi dòng một id:
        img_0001
        img_0002
    Dùng để kiểm tra "không bỏ sót mẫu": mọi id trong danh sách phải có
    dự đoán và có nhãn chuẩn.

(4) Nhãn tập H / R (tuỳ chọn) -- lấy từ:
      a. trường "split" ngay trong file nhãn: {"id": ..., "text": ..., "split": "H"},
      b. hoặc file riêng (TSV/CSV): phần tử đầu tiên là id, phần tử thứ hai là nhãn,
         ví dụ:  img_0001<TAB>H

==========================================================================
Cách dùng (ví dụ)
==========================================================================
    # Chấm một phương pháp
    python evaluate_ar.py \
        --gt   01_data/ground_truth.jsonl \
        --pred 03_predictions/ppocrv6_baseline.jsonl \
        --test-ids 01_data/test_ids.txt \
        --splits 01_data/test_splits.tsv \
        --detail 04_results/detail_ppocrv6.csv \
        --out    04_results/ar_ppocrv6.csv

    # So sánh nhiều phương pháp -> comparison.csv
    python evaluate_ar.py \
        --gt 01_data/ground_truth.jsonl \
        --pred 03_predictions/ppocrv6_baseline.jsonl \
        --pred 03_predictions/proposed_method.jsonl \
        --test-ids 01_data/test_ids.txt \
        --splits 01_data/test_splits.tsv \
        --out 04_results/comparison.csv

    # Chạy bộ kiểm thử
    python test_evaluate_ar.py

Các quy tắc chuẩn hóa có thể đổi qua tham số dòng lệnh (xem --help):
    --unicode-form NFKC|NFC|none   (mặc định NFKC)
    --keep-whitespace             (mặc định: gộp khoảng trắng thừa, strip 2 đầu)
    --case-sensitive / --ignore-case  (mặc định: phân biệt hoa/thường)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


# ==========================================================================
# PHẦN 1: CHUẨN HÓA VĂN BẢN
# ==========================================================================

@dataclass(frozen=True)
class NormConfig:
    """Cấu hình quy tắc chuẩn hóa.

    Áp dụng GIỐNG HỆT cho cả ground truth và dự đoán -- nếu áp dụng khác nhau
    thì kết quả chấm là vô nghĩa.

    unicode_form:
        "NFKC" -- gộp full-width thành half-width (Ａ -> A, １ -> 1),
                  gộp ký tự tổ hợp (dấu tiếng Việt, ế -> ế dựng sẵn).
        "NFC"  -- chỉ gộp ký tự tổ hợp, KHÔNG đổi full-width -> half-width.
        "none" -- giữ nguyên.
    collapse_whitespace:
        True  -- strip hai đầu + gộp mọi dãy khoảng trắng thành 1 dấu cách.
        False -- giữ nguyên khoảng trắng.
    case_sensitive:
        True  -- "A" khác "a" (coi là sai 1 ký tự).
        False -- lowercase trước khi so sánh.
    """

    unicode_form: str = "NFKC"
    collapse_whitespace: bool = True
    case_sensitive: bool = True

    def describe(self) -> str:
        """Mô tả cấu hình dạng chuỗi để ghi vào file kết quả (tái lập được)."""
        return (
            f"unicode={self.unicode_form};"
            f"whitespace={'collapse' if self.collapse_whitespace else 'keep'};"
            f"case={'sensitive' if self.case_sensitive else 'insensitive'}"
        )


def normalize_text(text: str, cfg: NormConfig) -> str:
    """Chuẩn hóa một chuỗi theo cấu hình đã chốt."""
    if text is None:
        return ""

    # 1) Chuẩn hóa Unicode (NFKC gộp luôn full-width -> half-width).
    if cfg.unicode_form and cfg.unicode_form.lower() != "none":
        text = unicodedata.normalize(cfg.unicode_form.upper(), text)

    # 2) Xử lý khoảng trắng.
    if cfg.collapse_whitespace:
        # split() không tham số tự tách theo mọi loại khoảng trắng
        # (space, tab, xuống dòng, NBSP...) rồi nối lại bằng 1 dấu cách.
        text = " ".join(text.split())

    # 3) Phân biệt hoa/thường.
    if not cfg.case_sensitive:
        text = text.lower()

    return text


# ==========================================================================
# PHẦN 2: CĂN CHỈNH CHUỖI (LEVENSHTEIN) VÀ TÍNH S / D / I
# ==========================================================================

@dataclass
class AlignStats:
    """Kết quả căn chỉnh của MỘT mẫu."""

    subs: int = 0   # S -- thay thế ký tự
    dels: int = 0   # D -- bỏ sót ký tự (có trong chuẩn, không có trong dự đoán)
    ins: int = 0    # I -- thêm ký tự (có trong dự đoán, không có trong chuẩn)
    n_ref: int = 0  # N -- số ký tự của chuỗi chuẩn

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins

    @property
    def ar(self) -> float:
        """AR (%) của riêng mẫu này. N = 0 (chuỗi chuẩn rỗng) trả về 100 nếu
        dự đoán cũng rỗng, ngược lại 0 -- xem quy tắc biên bên dưới."""
        if self.n_ref == 0:
            return 100.0 if self.errors == 0 else 0.0
        return 100.0 * (1.0 - self.errors / self.n_ref)


def _levenshtein_counts(ref: str, hyp: str) -> AlignStats:
    """Tính S, D, I tối thiểu giữa ref (chuẩn) và hyp (dự đoán).

    Ý tưởng quy hoạch động:
        dp[i][j] = chi phí sửa nhỏ nhất để biến ref[:i] thành hyp[:j].
    Chi phí mỗi phép là 1, nên dp[n][m] chính là khoảng cách Levenshtein.
    Để đếm được S/D/I riêng biệt (không chỉ tổng), ô dp[i][j] lưu một bộ
    (chi phí, S, D, I) và khi chọn bước đi ta chọn bước có chi phí nhỏ nhất;
    nếu hoà thì ưu tiên "khớp/thay thế" trước "xóa" trước "thêm"
    -- quy ước này cố định để kết quả chấm tái lập được.

    Quy ước đếm (thứ tự ref là ứng viên số 1):
        - ref[i-1] == hyp[j-1]:  khớp,           (i-1, j-1), không tăng gì.
        - ref[i-1] != hyp[j-1]:  thay thế,       (i-1, j-1), S += 1.
        - bỏ qua ký tự chuẩn:    xóa khỏi ref,   (i-1, j  ), D += 1.
        - bỏ qua ký tự dự đoán:  thêm vào ref,   (i  , j-1), I += 1.
    """
    n, m = len(ref), len(hyp)

    # Mỗi ô: tuple (cost, subs, dels, ins).
    INF = (10**9, 0, 0, 0)
    dp: list[list[tuple[int, int, int, int]]] = [[INF] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0)

    for i in range(n + 1):
        for j in range(m + 1):
            cur = dp[i][j]
            if cur[0] >= 10**9:
                continue
            cost, s, d, ins = cur

            def relax(ni: int, nj: int, new: tuple[int, int, int, int]) -> None:
                """Cập nhật ô đích nếu chi phí mới nhỏ hơn chi phí hiện tại."""
                if ni <= n and nj <= m and new < dp[ni][nj]:
                    dp[ni][nj] = new

            if i < n and j < m:
                if ref[i] == hyp[j]:
                    relax(i + 1, j + 1, (cost, s, d, ins))              # khớp
                else:
                    relax(i + 1, j + 1, (cost + 1, s + 1, d, ins))      # thay thế
            if i < n:
                relax(i + 1, j, (cost + 1, s, d + 1, ins))              # bỏ sót (D)
            if j < m:
                relax(i, j + 1, (cost + 1, s, d, ins + 1))              # thêm (I)

    _, s, d, ins = dp[n][m]
    return AlignStats(subs=s, dels=d, ins=ins, n_ref=n)


def score_pair(ref_raw: str, hyp_raw: str, cfg: NormConfig) -> AlignStats:
    """Chuẩn hóa hai chuỗi rồi căn chỉnh. Đây là hàm mà bộ test gọi trực tiếp."""
    ref = normalize_text(ref_raw, cfg)
    hyp = normalize_text(hyp_raw, cfg)
    return _levenshtein_counts(ref, hyp)


# ==========================================================================
# PHẦN 3: ĐỌC VÀ KIỂM TRA FILE DỰ ĐOÁN / NHÃN
# ==========================================================================

class EvalError(Exception):
    """Lỗi dữ liệu đầu vào: thiếu mẫu, trùng mẫu, id lạ, JSON hỏng..."""


def read_jsonl_ids_text(path: Path, what: str) -> dict[str, str]:
    """Đọc file JSONL dạng {"id": ..., "text": ...} -> dict {id: text}.

    Kiểm tra ngay khi đọc:
        - JSON hợp lệ, là object, có trường "id" và "text".
        - id không được trùng.
        - id không được rỗng.
    Mọi vi phạm đều ném EvalError với thông báo chỉ rõ dòng nào.
    """
    result: dict[str, str] = {}
    seen_line: dict[str, int] = {}

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue  # bỏ qua dòng trống
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalError(f"{what} ({path}), dòng {lineno}: JSON hỏng -- {exc}") from exc

            if not isinstance(obj, dict) or "id" not in obj or "text" not in obj:
                raise EvalError(
                    f"{what} ({path}), dòng {lineno}: thiếu trường 'id' hoặc 'text'"
                )

            sample_id = str(obj["id"]).strip()
            if not sample_id:
                raise EvalError(f"{what} ({path}), dòng {lineno}: 'id' rỗng")

            if sample_id in result:
                raise EvalError(
                    f"{what} ({path}): mã mẫu trùng '{sample_id}' "
                    f"(dòng {seen_line[sample_id]} và dòng {lineno})"
                )

            result[sample_id] = str(obj["text"])
            seen_line[sample_id] = lineno

    if not result:
        raise EvalError(f"{what} ({path}) không có dòng dữ liệu nào")
    return result


def read_test_ids(path: Path) -> list[str]:
    """Đọc danh sách id chính thức (mỗi dòng một id, dòng rỗng bị bỏ qua)."""
    ids = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    ids = [i for i in ids if i]
    if not ids:
        raise EvalError(f"Danh sách test ({path}) rỗng")
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise EvalError(f"Danh sách test ({path}) có id trùng: {dup[:10]}")
    return ids


def read_splits(path: Path | None, gt_objects: dict[str, dict] | None = None) -> dict[str, str]:
    """Gom nhãn tập H/R từ file nhãn riêng hoặc từ trường 'split' trong GT."""
    splits: dict[str, str] = {}

    # Ưu tiên file nhãn riêng nếu có.
    if path is not None:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.replace(",", "\t").split("\t")
            if len(parts) < 2:
                raise EvalError(
                    f"File nhãn tập ({path}), dòng {lineno}: cần ít nhất 2 cột (id, H/R)"
                )
            sid, split = parts[0].strip(), parts[1].strip().upper()
            if split not in ("H", "R"):
                raise EvalError(
                    f"File nhãn tập ({path}), dòng {lineno}: nhãn '{split}' không hợp lệ (chỉ nhận H hoặc R)"
                )
            splits[sid] = split
        return splits

    # Không có file riêng -> lấy trường "split" trong GT.
    if gt_objects:
        for sid, obj in gt_objects.items():
            val = obj.get("split")
            if val is not None:
                splits[sid] = str(val).strip().upper()
    return splits


# ==========================================================================
# PHẦN 4: CHẤM ĐIỂM MỘT PHƯƠNG PHÁP
# ==========================================================================

@dataclass
class MethodResult:
    """Kết quả chấm của MỘT phương pháp trên MỘT tập (H, R hoặc ALL)."""

    method: str
    split: str
    num_samples: int = 0
    subs: int = 0
    dels: int = 0
    ins: int = 0
    n_ref: int = 0
    skipped_empty_gt: int = 0  # số mẫu GT rỗng đã loại khỏi N

    @property
    def ar(self) -> float:
        if self.n_ref == 0:
            return 100.0 if self.errors == 0 else 0.0
        return 100.0 * (1.0 - self.errors / self.n_ref)

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins


@dataclass
class DetailRow:
    """Một dòng chi tiết của một mẫu (xuất ra CSV để phân tích lỗi)."""

    method: str
    sample_id: str
    split: str
    s: int
    d: int
    i: int
    n: int
    ar: float
    ref: str
    hyp: str


def score_method(
    method: str,
    predictions: dict[str, str],
    ground_truth: dict[str, str],
    test_ids: list[str] | None,
    splits: dict[str, str],
    cfg: NormConfig,
    strict_missing: bool = True,
) -> tuple[list[MethodResult], list[DetailRow]]:
    """Chấm một phương pháp và trả về (bảng tổng hợp, chi tiết từng mẫu).

    Quy tắc kiểm tra (theo giao thức đã chốt):
        - Mọi id trong test_ids PHẢI có mặt trong cả dự đoán và GT
          -> nếu thiếu: báo lỗi khi strict_missing=True (mặc định),
             ngược lại coi như dự đoán rỗng (tính toàn bộ là D).
        - id trong dự đoán nhưng không có trong GT  -> báo lỗi (không thể chấm).
        - id trong dự đoán nhưng không có trong test_ids -> báo lỗi (mã lạ).
        - GT rỗng -> loại khỏi N, đếm vào skipped_empty_gt, in cảnh báo.
    """
    # 1) Đối chiếu id giữa dự đoán và danh sách test.
    ids_to_score: list[str] = list(test_ids) if test_ids is not None else sorted(ground_truth)

    missing_pred = [i for i in ids_to_score if i not in predictions]
    extra_pred = [i for i in predictions if i not in set(ids_to_score)]
    missing_gt = [i for i in ids_to_score if i not in ground_truth]

    errors: list[str] = []
    if extra_pred:
        errors.append(f"{len(extra_pred)} mã lạ trong dự đoán (không có trong danh sách test): {extra_pred[:5]}")
    if missing_gt:
        errors.append(f"{len(missing_gt)} mẫu thiếu nhãn chuẩn (ground truth): {missing_gt[:5]}")
    if missing_pred and strict_missing:
        errors.append(
            f"{len(missing_pred)} mẫu thiếu dự đoán: {missing_pred[:5]}"
            " (dùng --allow-missing-pred để tính là dự đoán rỗng thay vì báo lỗi)"
        )
    if errors:
        raise EvalError(f"[{method}] " + "; ".join(errors))

    # 2) Chấm từng mẫu, cộng dồn theo tập ALL/H/R.
    buckets: dict[str, MethodResult] = {
        "ALL": MethodResult(method=method, split="ALL"),
        "H": MethodResult(method=method, split="H"),
        "R": MethodResult(method=method, split="R"),
    }
    details: list[DetailRow] = []

    for sid in ids_to_score:
        ref_raw = ground_truth[sid]
        hyp_raw = predictions.get(sid, "")  # thiếu dự đoán -> coi là rỗng
        split = splits.get(sid, "ALL")      # mẫu không có nhãn -> chỉ vào ALL

        st = score_pair(ref_raw, hyp_raw, cfg)

        # GT rỗng: không có ký tự nào để chấm -> loại khỏi N (tránh chia cho 0),
        # nhưng vẫn đếm và cảnh báo để không âm thầm mất mẫu.
        for key in ("ALL",) + ((split,) if split in ("H", "R") else ()):
            bucket = buckets[key]
            bucket.num_samples += 1
            if st.n_ref == 0:
                bucket.skipped_empty_gt += 1
                continue
            bucket.subs += st.subs
            bucket.dels += st.dels
            bucket.ins += st.ins
            bucket.n_ref += st.n_ref

        details.append(
            DetailRow(
                method=method, sample_id=sid, split=split,
                s=st.subs, d=st.dels, i=st.ins, n=st.n_ref, ar=round(st.ar, 2),
                ref=normalize_text(ref_raw, cfg), hyp=normalize_text(hyp_raw, cfg),
            )
        )

    return [buckets["ALL"], buckets["H"], buckets["R"]], details


# ==========================================================================
# PHẦN 5: GHI KẾT QUẢ
# ==========================================================================

COMPARISON_COLUMNS = ["method", "split", "num_samples", "S", "D", "I", "N", "AR(%)", "empty_gt_skipped"]


def write_comparison(path: Path, results: list[MethodResult], only_with_samples: bool = True) -> None:
    """Ghi comparison.csv: một dòng cho mỗi (phương pháp, tập)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COMPARISON_COLUMNS)
        for r in results:
            if only_with_samples and r.num_samples == 0:
                continue
            w.writerow([
                r.method, r.split, r.num_samples, r.subs, r.dels, r.ins,
                r.n_ref, f"{r.ar:.2f}", r.skipped_empty_gt,
            ])


def write_detail(path: Path, details: list[DetailRow]) -> None:
    """Ghi file chi tiết từng mẫu (dùng cho phân tích lỗi)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "id", "split", "S", "D", "I", "N", "AR(%)", "ref", "hyp"])
        for d in details:
            w.writerow([d.method, d.sample_id, d.split, d.s, d.d, d.i, d.n, f"{d.ar:.2f}", d.ref, d.hyp])


# ==========================================================================
# PHẦN 6: GIAO DIỆN DÒNG LỆNH
# ==========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chấm AR cho bài toán OCR (cấp ký tự, công thức 100*(1-(S+D+I)/N)).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--gt", required=True, type=Path, help="File ground truth (JSONL: id, text)")
    p.add_argument("--pred", required=True, action="append", type=Path,
                   help="File dự đoán (JSONL: id, text). Có thể lặp lại nhiều lần để so sánh.")
    p.add_argument("--test-ids", type=Path, default=None,
                   help="Danh sách id test chính thức (mỗi dòng một id)")
    p.add_argument("--splits", type=Path, default=None,
                   help="File nhãn tập H/R (TSV/CSV: id, H/R). Không có thì đọc trường 'split' trong GT.")
    p.add_argument("--out", type=Path, default=None, help="Ghi bảng tổng hợp ra CSV")
    p.add_argument("--detail", type=Path, default=None, help="Ghi chi tiết từng mẫu ra CSV")
    p.add_argument("--allow-missing-pred", action="store_true",
                   help="Mẫu thiếu dự đoán thì tính là dự đoán rỗng thay vì báo lỗi")
    p.add_argument("--unicode-form", choices=["NFKC", "NFC", "none"], default="NFKC",
                   help="Chuẩn hóa Unicode (mặc định NFKC: gộp full-width và ký tự tổ hợp)")
    p.add_argument("--keep-whitespace", action="store_true",
                   help="Giữ nguyên khoảng trắng (mặc định: strip + gộp khoảng trắng thừa)")
    p.add_argument("--ignore-case", action="store_true",
                   help="Không phân biệt hoa/thường (mặc định: phân biệt)")
    return p


def main(argv: list[str] | None = None) -> int:
    # Console Windows mặc định dùng codepage cp1252/cp437 -> in tiếng Việt có dấu
    # hoặc chữ Hán sẽ lỗi UnicodeEncodeError. Chuyển stdout/stderr sang UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass  # stream bị chuyển hướng đặc biệt -> bỏ qua, vẫn chạy tiếp

    args = build_parser().parse_args(argv)

    cfg = NormConfig(
        unicode_form=args.unicode_form,
        collapse_whitespace=not args.keep_whitespace,
        case_sensitive=not args.ignore_case,
    )

    try:
        ground_truth = read_jsonl_ids_text(args.gt, "Ground truth")
        test_ids = read_test_ids(args.test_ids) if args.test_ids else None
        splits = read_splits(args.splits)
    except EvalError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1

    all_results: list[MethodResult] = []
    all_details: list[DetailRow] = []

    for pred_path in args.pred:
        method = pred_path.stem  # tên phương pháp = tên file (vd: ppocrv6_baseline)
        try:
            predictions = read_jsonl_ids_text(pred_path, f"Dự đoán '{method}'")
            results, details = score_method(
                method, predictions, ground_truth, test_ids, splits, cfg,
                strict_missing=not args.allow_missing_pred,
            )
        except EvalError as exc:
            print(f"LỖI: {exc}", file=sys.stderr)
            return 1
        all_results.extend(results)
        all_details.extend(details)

    # ----- In bảng kết quả ra màn hình -----
    print(f"Quy tắc chuẩn hóa: {cfg.describe()}")
    print()
    print(f"{'phương pháp':<24}{'tập':<6}{'mẫu':>6}{'S':>8}{'D':>8}{'I':>8}{'N':>10}{'AR(%)':>9}")
    print("-" * 79)
    for r in all_results:
        if r.num_samples == 0:
            continue
        print(f"{r.method:<24}{r.split:<6}{r.num_samples:>6}{r.subs:>8}{r.dels:>8}"
              f"{r.ins:>8}{r.n_ref:>10}{r.ar:>9.2f}")
    print()

    # Cảnh báo mẫu GT rỗng (bị loại khỏi N nhưng không bị bỏ âm thầm).
    for r in all_results:
        if r.skipped_empty_gt and r.split == "ALL":
            print(f"CẢNH BÁO: {r.method}: {r.skipped_empty_gt} mẫu có ground truth rỗng "
                  f"-> đã loại khỏi N (không tính vào AR).")

    # ----- Ghi file -----
    if args.out:
        write_comparison(args.out, all_results)
        print(f"Đã ghi bảng tổng hợp: {args.out}")
    if args.detail:
        write_detail(args.detail, all_details)
        print(f"Đã ghi chi tiết từng mẫu: {args.detail}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
