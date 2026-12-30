#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_predictions.py -- Kiểm tra tính đầy đủ và nhất quán của file dự đoán.

Mục đích: phần "kiểm tra tính đầy đủ và nhất quán của file dự đoán" trong
giao thức đánh giá -- chạy TRƯỚC khi chấm điểm, để không bị "dồn vào cuối".

Các kiểm tra (không cần ground truth):

  1. Định dạng: mỗi dòng JSON, có sample_id, pred (và score nếu có).
  2. Đầy đủ: sample_id duy nhất, không trùng, không rỗng.
  3. Cú pháp id: mẫu <R|H>_<page_id>_<line_id>:
       - chữ cái đầu phải là R hoặc H,
       - page_id và line_id không rỗng.
  4. Nhất quán R/H: nếu chạy trên cả 2 tập, số mẫu R và H phải bằng nhau
     và cùng bộ (page_id, line_id) -- vì 1 trang có cả ảnh R và H.
  5. Score hợp lệ: nếu có trường score, phải nằm trong [0, 1].
  6. Dự đoán rỗng: đếm số mẫu có pred rỗng để biết trước dữ liệu "khó".

Cách dùng:
    python check_predictions.py 03_predictions/ppocrv6_baseline.jsonl \
        --out 04_results/baseline_check.txt

Các kiểm tra 3, 4 được bật/tắt bằng cờ để dùng được với các dataset khác.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Mẫu id M5HisDoc: "H_image_2000_004" hoặc "R_image_2000_004"
ID_PATTERN = re.compile(r"^([HR])_([A-Za-z0-9_]+)_([A-Za-z0-9_]+)$")


class CheckError(Exception):
    pass


def check_file(path: Path, check_res: bool = False, check_scores: bool = True) -> dict:
    """Chạy toàn bộ các kiểm tra, trả về dict tóm tắt kết quả."""
    report: dict = {
        "file": str(path),
        "total_lines": 0,
        "valid_samples": 0,
        "problems": [],
        "front_train": 0,
        "front_test": 0,
        "empty_pred": 0,
        "score_out_of_range": 0,
        "duplicate_ids": 0,
        "bad_id_format": 0,
        "r_count": 0,
        "h_count": 0,
        "h_pairs": set(),
        "r_pairs": set(),
    }

    seen: dict[str, int] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    report["total_lines"] = len(lines)

    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            report["problems"].append(f"dòng {lineno}: JSON hỏng -- {exc}")
            continue

        if not isinstance(obj, dict) or "sample_id" not in obj:
            report["problems"].append(f"dòng {lineno}: thiếu trường 'sample_id'")
            continue

        sid = str(obj["sample_id"]).strip()
        if not sid:
            report["problems"].append(f"dòng {lineno}: 'sample_id' rỗng")
            continue

        # 1) id trùng
        if sid in seen:
            report["duplicate_ids"] += 1
            report["problems"].append(
                f"mã mẫu trùng '{sid}' (dòng {seen[sid]} và dòng {lineno})"
            )
            continue
        seen[sid] = lineno

        # 2) cú pháp id
        m = ID_PATTERN.match(sid)
        if not m:
            report["bad_id_format"] += 1
            report["problems"].append(f"dòng {lineno}: id '{sid}' không đúng mẫu <R|H>_<page>_<line>")
            continue
        subset_letter, page_id, line_id = m.groups()
        if subset_letter == "H":
            report["h_count"] += 1
            report["h_pairs"].add((page_id, line_id))
        else:
            report["r_count"] += 1
            report["r_pairs"].add((page_id, line_id))

        # 3) dự đoán rỗng
        pred = obj.get("pred", "")
        if isinstance(pred, str) and not pred.strip():
            report["empty_pred"] += 1

        # 4) score hợp lệ
        if check_scores and "score" in obj:
            try:
                score = float(obj["score"])
                if not (0.0 <= score <= 1.0):
                    report["score_out_of_range"] += 1
                    report["problems"].append(
                        f"dòng {lineno}: score {score} nằm ngoài [0,1]"
                    )
            except (TypeError, ValueError):
                report["problems"].append(f"dòng {lineno}: score không phải số")

        report["valid_samples"] += 1

    # 5) nhất quán R/H: cùng bộ (page_id, line_id)
    if check_res and report["r_count"] and report["h_count"]:
        only_h = report["h_pairs"] - report["r_pairs"]
        only_r = report["r_pairs"] - report["h_pairs"]
        if only_h:
            report["problems"].append(f"{len(only_h)} cặp (page,line) chỉ có ở H: {sorted(only_h)[:5]}")
        if only_r:
            report["problems"].append(f"{len(only_r)} cặp (page,line) chỉ có ở R: {sorted(only_r)[:5]}")

    return report


def render_report(report: dict) -> str:
    """Dựng văn bản báo cáo dạng con người đọc được."""
    lines = [
        f"Kiểm tra file: {report['file']}",
        "=" * 70,
        f"Tổng dòng         : {report['total_lines']}",
        f"Mẫu hợp lệ        : {report['valid_samples']}",
        f"  - H             : {report['h_count']}",
        f"  - R             : {report['r_count']}",
        f"  - dự đoán rỗng : {report['empty_pred']}",
        f"  - id trùng      : {report['duplicate_ids']}",
        f"  - id sai mẫu    : {report['bad_id_format']}",
        f"  - score ngoài [0,1]: {report['score_out_of_range']}",
        "",
        "NHẬN XÉT:",
    ]
    if not report["problems"]:
        lines.append("  OK -- không phát hiện vấn đề nào.")
    else:
        lines.append(f"  Có {len(report['problems'])} vấn đề:")
        for p in report["problems"]:
            lines.append(f"    - {p}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass

    parser = argparse.ArgumentParser(description="Kiểm tra tính hợp lệ của file dự đoán.")
    parser.add_argument("file", type=Path, help="File dự đoán JSONL cần kiểm tra")
    parser.add_argument("--no-rh-check", action="store_true",
                        help="Tắt kiểm tra nhất quán R/H")
    parser.add_argument("--no-score-check", action="store_true",
                        help="Bỏ qua kiểm tra score")
    parser.add_argument("--out", type=Path, default=None, help="Ghi báo cáo ra file")
    args = parser.parse_args(argv)

    report = check_file(args.file, check_res=not args.no_rh_check,
                        check_scores=not args.no_score_check)
    text = render_report(report)

    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Đã ghi báo cáo: {args.out}")

    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
