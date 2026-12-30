#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_ar_m5.py -- Chấm AR theo giao thức A cho dữ liệu M5HisDoc (format thật).

==========================================================================
Vì sao có file này?
==========================================================================
File evaluate_ar.py (bản đầu) viết cho format giả định {"id","text"}.
Nhưng dữ liệu thật của nhóm (M5HisDoc) dùng format khác:

    - File ground truth = MANIFEST M5HisDoc:
        {"sample_id": "H_image_2000_004",
         "image": "val_test/lines/test/H/images/image_2000_004.png",
         "label": "史记...", "subset": "H", "split": "test", ...}

    - File dự đoán = đầu ra của run_baseline.py (thịnh):
        {"sample_id": "H_image_2000_004", "pred": "史记...", "score": 0.938}

File này đọc đúng format đó:
    - nhãn chuẩn (GT) lấy từ trường "label" trong manifest,
    - văn bản dự đoán lấy từ trường "pred",
    - nhãn tập H/R lấy từ trường "subset" (không cần file splits riêng).

Tổ chức mã được giữ gần như giống evaluate_ar.py để dễ đọc song song:
    Phần 1: chuẩn hóa văn bản    (NormConfig, normalize_text)
    Phần 2: căn chỉnh Levenshtein (score_pair)
    Phần 3: đọc và kiểm tra file   (read_manifest, read_predictions)
    Phần 4: chấm điểm              (score_method)
    Phần 5: ghi kết quả           (write_comparison, write_detail)
    Phần 6: dòng lệnh CLI

==========================================================================
Cách dùng
==========================================================================
Chấm một phương pháp (vd baseline của Thịnh):
    python evaluate_ar_m5.py \
        --gt    /đường/dẫn/manifest_test.jsonl \
        --pred  03_predictions/ppocrv6_baseline.jsonl \
        --out   04_results/ar_ppocrv6.csv \
        --detail 04_results/detail_ppocrv6.csv

So sánh nhiều phương pháp -> comparison.csv:
    python evaluate_ar_m5.py \
        --gt /đường/dẫn/manifest_test.jsonl \
        --pred 03_predictions/ppocrv6_baseline.jsonl \
        --pred 03_predictions/proposed_method.jsonl \
        --out 04_results/comparison.csv

Đọc danh sách id test từ manifest thật (mặc định): chấm TOÀN BỘ test.
Nếu muốn chấm riêng một tập mẫu con (vd chỉ các mẫu trong mẫu 4000
của Thịnh), dùng --test-ids:
    python evaluate_ar_m5.py \
        --gt /đường/dẫn/manifest_test.jsonl \
        --pred 03_predictions/ppocrv6_baseline.jsonl \
        --test-ids <manifest_sample_4000.jsonl> \
        --out 04_results/ar_baseline_sample4000.csv

Các quy tắc chuẩn hóa giống hệt evaluate_ar.py: NFKC, gộp khoảng trắng,
phân biệt hoa/thường (có thể đổi bằng tham số dòng lệnh).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path


# ==========================================================================
# PHẦN 1: CHUẨN HÓA VĂN BẢN
# ==========================================================================

@dataclass(frozen=True)
class NormConfig:
    """Cấu hình chuẩn hóa (giống hệt evaluate_ar.py).

    unicode_form: NFKC (gộp full-width + ký tự tổ hợp), NFC, hoặc none.
    collapse_whitespace: True = strip + gộp khoảng trắng thừa.
    case_sensitive: True = phân biệt hoa/thường.
    """

    unicode_form: str = "NFKC"
    collapse_whitespace: bool = True
    case_sensitive: bool = True

    def describe(self) -> str:
        return (
            f"unicode={self.unicode_form};"
            f"whitespace={'collapse' if self.collapse_whitespace else 'keep'};"
            f"case={'sensitive' if self.case_sensitive else 'insensitive'}"
        )


def normalize_text(text: str, cfg: NormConfig) -> str:
    """Chuẩn hóa một chuỗi (áp dụng giống nhau cho GT và dự đoán)."""
    if text is None:
        return ""
    if cfg.unicode_form and cfg.unicode_form.lower() != "none":
        text = unicodedata.normalize(cfg.unicode_form.upper(), text)
    if cfg.collapse_whitespace:
        text = " ".join(text.split())
    if not cfg.case_sensitive:
        text = text.lower()
    return text


# ==========================================================================
# PHẦN 2: CĂN CHỈNH CHUỖI (LEVENSHTEIN) VÀ TÍNH S / D / I
# ==========================================================================

@dataclass
class AlignStats:
    """Kết quả căn chỉnh của MỘT mẫu: S, D, I, N."""

    subs: int = 0   # S -- thay thế
    dels: int = 0   # D -- bỏ sót
    ins: int = 0    # I -- thêm
    n_ref: int = 0  # N -- số ký tự chuẩn

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins

    @property
    def ar(self) -> float:
        if self.n_ref == 0:
            return 100.0 if self.errors == 0 else 0.0
        return 100.0 * (1.0 - self.errors / self.n_ref)


def _levenshtein_counts(ref: str, hyp: str) -> AlignStats:
    """Tính S/D/I tối thiểu bằng quy hoạch động (xem giải thích trong evaluate_ar.py).

    Mỗi ô dp[i][j] lưu (cost, subs, dels, ins). Ưu tiên chọn bước có chi phí
    nhỏ nhất; nếu hoà thì ưu tiên khớp/thay thế trước xóa trước thêm
    (quy ước cố định để kết quả tái lập được).
    """
    n, m = len(ref), len(hyp)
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
                if ni <= n and nj <= m and new < dp[ni][nj]:
                    dp[ni][nj] = new

            if i < n and j < m:
                if ref[i] == hyp[j]:
                    relax(i + 1, j + 1, (cost, s, d, ins))          # khớp
                else:
                    relax(i + 1, j + 1, (cost + 1, s + 1, d, ins))  # thay thế
            if i < n:
                relax(i + 1, j, (cost + 1, s, d + 1, ins))          # xóa (D)
            if j < m:
                relax(i, j + 1, (cost + 1, s, d, ins + 1))          # thêm (I)

    _, s, d, ins = dp[n][m]
    return AlignStats(subs=s, dels=d, ins=ins, n_ref=n)


def score_pair(ref_raw: str, hyp_raw: str, cfg: NormConfig) -> AlignStats:
    """Chuẩn hóa rồi căn chỉnh hai chuỗi."""
    return _levenshtein_counts(normalize_text(ref_raw, cfg), normalize_text(hyp_raw, cfg))


# ==========================================================================
# PHẦN 3: ĐỌC VÀ KIỂ TRA FILE (FORMAT M5HISDOC)
# ==========================================================================

class EvalError(Exception):
    """Lỗi dữ liệu đầu vào: thiếu mẫu, trùng mẫu, id lạ, JSON hỏng..."""


def read_manifest(path: Path, what: str = "Manifest") -> tuple[dict[str, str], dict[str, str]]:
    """Đọc manifest M5HisDoc -> (dict {sample_id: label}, dict {sample_id: subset}).

    Mỗi dòng JSON phải có:
        - "sample_id" : mã mẫu (duy nhất)
        - "label"     : nhãn chuẩn (ground truth)
        - "subset"    : "H" hoặc "R" (để chia tập chấm)
    Mọi vi phạm đều ném EvalError kèm số dòng.
    """
    labels: dict[str, str] = {}
    subsets: dict[str, str] = {}
    seen_line: dict[str, int] = {}

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalError(f"{what} ({path}), dòng {lineno}: JSON hỏng -- {exc}") from exc
            if not isinstance(obj, dict):
                raise EvalError(f"{what} ({path}), dòng {lineno}: không phải object JSON")

            sid = obj.get("sample_id")
            if sid is None:
                raise EvalError(f"{what} ({path}), dòng {lineno}: thiếu trường 'sample_id'")
            sid = str(sid).strip()
            if not sid:
                raise EvalError(f"{what} ({path}), dòng {lineno}: 'sample_id' rỗng")

            if sid in labels:
                raise EvalError(
                    f"{what} ({path}): mã mẫu trùng '{sid}' "
                    f"(dòng {seen_line[sid]} và dòng {lineno})"
                )

            labels[sid] = str(obj.get("label", ""))

            subset = str(obj.get("subset", ""))
            if subset.upper() not in ("H", "R"):
                raise EvalError(
                    f"{what} ({path}), dòng {lineno}: subset '{subset}' không hợp lệ (chỉ nhận H hoặc R)"
                )
            subsets[sid] = subset.upper()
            seen_line[sid] = lineno

    if not labels:
        raise EvalError(f"{what} ({path}) không có dòng dữ liệu nào")
    return labels, subsets


def read_predictions(path: Path, what: str = "Dự đoán") -> dict[str, str]:
    """Đọc file dự đoán JSONL -> dict {sample_id: pred}.

    Mỗi dòng phải có "sample_id" và "pred" (pred có thể rỗng).
    Kiểm tra: JSON hợp lệ, thiếu trường, id rỗng, id trùng.
    """
    result: dict[str, str] = {}
    seen_line: dict[str, int] = {}

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalError(f"{what} ({path}), dòng {lineno}: JSON hỏng -- {exc}") from exc
            if not isinstance(obj, dict) or "sample_id" not in obj:
                raise EvalError(
                    f"{what} ({path}), dòng {lineno}: thiếu trường 'sample_id'"
                )
            sid = str(obj["sample_id"]).strip()
            if not sid:
                raise EvalError(f"{what} ({path}), dòng {lineno}: 'sample_id' rỗng")
            if sid in result:
                raise EvalError(
                    f"{what} ({path}): mã mẫu trùng '{sid}' "
                    f"(dòng {seen_line[sid]} và dòng {lineno})"
                )
            result[sid] = str(obj.get("pred", ""))
            seen_line[sid] = lineno

    if not result:
        raise EvalError(f"{what} ({path}) không có dòng dữ liệu nào")
    return result


def read_test_ids(path: Path) -> list[str]:
    """Đọc danh sách id từ một file hợp lệ: dùng được cả manifest (mọi dòng)
    lẫn file 1 id/dòng. Trả về list id theo đúng thứ tự file."""
    ids: list[str] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "sample_id" in obj:
                    ids.append(str(obj["sample_id"]).strip())
                    continue
            except json.JSONDecodeError:
                pass  # không phải JSON -> thử dạng "mỗi dòng một id"
            sid = line.strip()
            if not sid:
                continue
            ids.append(sid)
    if not ids:
        raise EvalError(f"Tệp danh sách test ({path}) rỗng hoặc không đọc được id nào")
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise EvalError(f"Danh sách test ({path}) có id trùng: {dup[:10]}")
    return ids


# ==========================================================================
# PHẦN 4: CHẤM ĐIỂM MỘT PHƯƠNG PHÁP
# ==========================================================================

@dataclass
class MethodResult:
    """Kết quả chấm của một phương pháp trên một tập (H, R hoặc ALL)."""

    method: str
    split: str
    num_samples: int = 0
    subs: int = 0
    dels: int = 0
    ins: int = 0
    n_ref: int = 0
    skipped_empty_gt: int = 0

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
    """Một dòng chi tiết của một mẫu (kèm label gốc để phân tích lỗi)."""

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
    labels: dict[str, str],
    subsets: dict[str, str],
    test_ids: list[str] | None,
    cfg: NormConfig,
    strict_missing: bool = True,
) -> tuple[list[MethodResult], list[DetailRow]]:
    """Chấm một phương pháp trên danh sách mẫu.

    Quy tắc kiểm tra (theo giao thức đã chốt):
        - Mọi id trong test_ids PHẢI có mặt trong cả dự đoán và GT
          -> nếu thiếu: báo lỗi khi strict_missing=True (mặc định),
             ngược lại coi như dự đoán rỗng (tính toàn bộ là D).
        - id trong dự đoán nhưng không có trong GT  -> báo lỗi.
        - id trong dự đoán nhưng không có trong test_ids -> báo lỗi (mã lạ).
        - GT rỗng -> loại khỏi N, đếm vào skipped_empty_gt, in cảnh báo.
    """
    ids_to_score: list[str] = list(test_ids) if test_ids is not None else sorted(labels)

    missing_pred = [i for i in ids_to_score if i not in predictions]
    extra_pred = [i for i in predictions if i not in set(ids_to_score)]
    missing_gt = [i for i in ids_to_score if i not in labels]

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

    buckets: dict[str, MethodResult] = {
        "ALL": MethodResult(method=method, split="ALL"),
        "H": MethodResult(method=method, split="H"),
        "R": MethodResult(method=method, split="R"),
    }
    details: list[DetailRow] = []

    for sid in ids_to_score:
        ref_raw = labels[sid]
        hyp_raw = predictions.get(sid, "")
        split = subsets.get(sid, "ALL")

        st = score_pair(ref_raw, hyp_raw, cfg)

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
        description="Chấm AR cho M5HisDoc (format thật: manifest label/subset + pred).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--gt", required=True, type=Path,
                   help="File manifest ground truth (JSONL: sample_id, label, subset)")
    p.add_argument("--pred", required=True, action="append", type=Path,
                   help="File dự đoán (JSONL: sample_id, pred). Lặp lại để so sánh nhiều phương pháp.")
    p.add_argument("--test-ids", type=Path, default=None,
                   help="Danh sách id cần chấm (manifest hoặc file 1 id/dòng). "
                        "Mặc định: dùng toàn bộ id trong --gt.")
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
                pass

    args = build_parser().parse_args(argv)

    cfg = NormConfig(
        unicode_form=args.unicode_form,
        collapse_whitespace=not args.keep_whitespace,
        case_sensitive=not args.ignore_case,
    )

    try:
        labels, subsets = read_manifest(args.gt, "Manifest ground truth")
        test_ids = read_test_ids(args.test_ids) if args.test_ids else None
    except EvalError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1

    all_results: list[MethodResult] = []
    all_details: list[DetailRow] = []

    for pred_path in args.pred:
        method = pred_path.stem
        try:
            predictions = read_predictions(pred_path, f"Dự đoán '{method}'")
            results, details = score_method(
                method, predictions, labels, subsets, test_ids, cfg,
                strict_missing=not args.allow_missing_pred,
            )
        except EvalError as exc:
            print(f"LỖI: {exc}", file=sys.stderr)
            return 1
        all_results.extend(results)
        all_details.extend(details)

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

    for r in all_results:
        if r.skipped_empty_gt and r.split == "ALL":
            print(f"CẢNH BÁO: {r.method}: {r.skipped_empty_gt} mẫu có ground truth rỗng "
                  f"-> đã loại khỏi N (không tính vào AR).")

    if args.out:
        write_comparison(args.out, all_results)
        print(f"Đã ghi bảng tổng hợp: {args.out}")
    if args.detail:
        write_detail(args.detail, all_details)
        print(f"Đã ghi chi tiết từng mẫu: {args.detail}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
