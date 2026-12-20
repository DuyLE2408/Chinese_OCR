#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prepare_data.py - TV1: kiểm tra chia tập và tạo manifest cho M5HisDoc.

Đầu vào
  --data-root : thư mục M5HisDoc, chứa split_train.txt, split_val.txt, split_test.txt
                (và char_dict.txt nếu có).
  --lines-root: thư mục chứa các ảnh dòng đã cắt bằng crop_lines.py. Có thể là thư mục
                đã giải nén lines_train.zip và lines_test_val.zip. Script tự tìm mọi
                labels.jsonl ở bất kỳ độ sâu nào, nên không phụ thuộc cách đóng zip.

Đầu ra (trong --out, mặc định <data-root>/manifests)
  manifest_train.jsonl, manifest_val.jsonl, manifest_test.jsonl
      {"sample_id","image","label","subset","split","page_id","line_id"}
      image là đường dẫn tương đối so với --lines-root.
  skipped.jsonl       : các mẫu bị loại (nhãn rỗng, nhãn '###', thiếu ảnh) kèm lý do.
  split_check.txt     : báo cáo kiểm tra (giao tập, thiếu/thừa trang, số lượng, ký tự lạ...).
  paddle_<split>.txt  : (tùy chọn --paddle) định dạng "ảnh<TAB>nhãn" cho PaddleOCR.

sample_id = <R|H>_<page_id>_<line_id>, ví dụ R_image_12_003. Duy nhất và ổn định.
"""
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
IGNORE_LABELS = {"###"}          # nhãn "bỏ qua" kiểu ICDAR, không có chữ để nhận dạng


def norm_id(tok):
    """'image_12.jpg' / 'path/image_12' -> 'image_12'."""
    return os.path.splitext(os.path.basename(tok.replace("\\", "/")))[0]


def load_splits(data_root):
    ids = {}
    for s in SPLITS:
        p = data_root / f"split_{s}.txt"
        if not p.exists():
            raise SystemExit(f"Không thấy {p}")
        with open(p, encoding="utf-8-sig") as f:
            ids[s] = {norm_id(l.split()[0]) for l in f if l.strip()}
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--lines-root", required=True)
    ap.add_argument("--out")
    ap.add_argument("--check-images", type=int, default=2000,
                    help="số ảnh lấy mẫu để mở thử và đo tỉ lệ dòng dọc (0 = bỏ qua)")
    ap.add_argument("--paddle", action="store_true", help="xuất thêm paddle_<split>.txt")
    a = ap.parse_args()

    t0 = time.time()
    data_root = Path(a.data_root).resolve()
    lines_root = Path(a.lines_root).resolve()
    out = Path(a.out).resolve() if a.out else data_root / "manifests"
    out.mkdir(parents=True, exist_ok=True)

    rep = []

    def log(msg=""):
        print(msg)
        rep.append(msg)

    # ---------- 1. chia tập ----------
    split_ids = load_splits(data_root)
    page2split = {}
    log("== 1. Chia tập theo split_*.txt ==")
    for s in SPLITS:
        log(f"{s:5s}: {len(split_ids[s])} trang")
        for pid in split_ids[s]:
            page2split[pid] = s
    problems = 0
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1:]:
            inter = split_ids[s1] & split_ids[s2]
            if inter:
                problems += 1
                log(f"LỖI: {s1} và {s2} giao nhau {len(inter)} trang, ví dụ {sorted(inter)[:5]}")
            else:
                log(f"OK : {s1} ∩ {s2} = rỗng")

    # ---------- 2. đọc labels.jsonl ----------
    label_files = sorted(p for p in lines_root.rglob("labels.jsonl") if out not in p.parents)
    if not label_files:
        raise SystemExit(f"Không tìm thấy labels.jsonl nào dưới {lines_root}")
    log("\n== 2. Các labels.jsonl tìm thấy ==")
    for p in label_files:
        log(f"  {p.relative_to(lines_root)}")

    samples = {}
    skipped = []
    unassigned = defaultdict(set)
    dup = dup_conflict = 0
    for lf in label_files:
        base = lf.parent
        with open(lf, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                subset = r.get("set") or base.name
                pid, lid = r["page_id"], r["line_id"]
                split = page2split.get(pid)
                if split is None:
                    unassigned[subset].add(pid)
                    continue
                sid = f"{subset}_{pid}_{lid}"
                text = r["text"].strip()
                if sid in samples:                     # cùng mẫu xuất hiện ở 2 nơi
                    dup += 1
                    if samples[sid]["label"] != text:
                        dup_conflict += 1
                    continue
                img_abs = (base / r["image"]).resolve()
                rec = {"sample_id": sid,
                       "image": img_abs.relative_to(lines_root).as_posix(),
                       "label": text, "subset": subset, "split": split,
                       "page_id": pid, "line_id": lid}
                if not text:
                    skipped.append({**rec, "reason": "nhãn rỗng"}); continue
                if text in IGNORE_LABELS:
                    skipped.append({**rec, "reason": "nhãn bỏ qua (###)"}); continue
                if not img_abs.exists():
                    skipped.append({**rec, "reason": "thiếu ảnh"}); continue
                samples[sid] = rec

    # ---------- 3. thống kê ----------
    log("\n== 3. Số lượng mẫu (dòng) và trang ==")
    cnt, pages = Counter(), defaultdict(set)
    for r in samples.values():
        cnt[(r["split"], r["subset"])] += 1
        pages[(r["split"], r["subset"])].add(r["page_id"])
    subsets = sorted({k[1] for k in cnt})
    log(f"{'split':6s}" + "".join(f"{'dòng ' + b:>14s}{'trang ' + b:>14s}" for b in subsets))
    for s in SPLITS:
        log(f"{s:6s}" + "".join(f"{cnt[(s, b)]:>14d}{len(pages[(s, b)]):>14d}" for b in subsets))
    log(f"Tổng: {len(samples)} mẫu hợp lệ")

    log("\n== 4. Kiểm tra nhất quán R/H và thiếu trang ==")
    for s in SPLITS:
        have = set().union(*[pages[(s, b)] for b in subsets]) if subsets else set()
        miss = split_ids[s] - have
        if miss:
            problems += 1
            log(f"CẢNH BÁO: {s} có {len(miss)} trang trong split nhưng không có dòng nào, "
                f"ví dụ {sorted(miss)[:5]}")
        else:
            log(f"OK : {s} đủ trang so với split_{s}.txt")
        for b in subsets:
            only = pages[(s, b)] - set().union(*[pages[(s, o)] for o in subsets if o != b])
            if only and len(subsets) > 1:
                problems += 1
                log(f"CẢNH BÁO: {s} có {len(only)} trang chỉ có ở {b}, không có ở tập còn lại, "
                    f"ví dụ {sorted(only)[:5]}")
    if unassigned:
        log("Trang có dòng nhưng không nằm trong split nào (đã bỏ qua): "
            + ", ".join(f"{b}={len(v)}" for b, v in unassigned.items()))
    if dup:
        log(f"Mẫu trùng sample_id ở nhiều nơi: {dup} (khác nhãn: {dup_conflict}); đã giữ bản đầu")
        if dup_conflict:
            problems += 1
    reasons = Counter(x["reason"] for x in skipped)
    log("Mẫu bị loại: " + (", ".join(f"{k}={v}" for k, v in reasons.items()) or "không có"))

    # ---------- 5. ảnh: mở thử, tỉ lệ dòng dọc ----------
    log("\n== 5. Kiểm tra ảnh (lấy mẫu) ==")
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if Image is None or a.check_images <= 0 or not samples:
        log("Bỏ qua (không có Pillow hoặc --check-images 0)")
    else:
        rng = random.Random(0)
        pick = rng.sample(sorted(samples), min(a.check_images, len(samples)))
        bad, tot, vert = [], Counter(), Counter()
        for sid in pick:
            r = samples[sid]
            try:
                with Image.open(lines_root / r["image"]) as im:
                    w, h = im.size
                    im.load()
            except Exception:
                bad.append(sid); continue
            key = (r["split"], r["subset"])
            tot[key] += 1
            vert[key] += h > w
        log(f"Đã mở thử {len(pick)} ảnh, lỗi: {len(bad)}" + (f", ví dụ {bad[:3]}" if bad else ""))
        if bad:
            problems += 1
        for key in sorted(tot):
            log(f"  {key[0]:5s}/{key[1]}: dòng dọc (cao > rộng) = {vert[key] / tot[key]:.1%}")
        log("  Nếu tỉ lệ dòng dọc cao, hãy xem lại crop_lines.py có dùng --rotate không "
            "(PP-OCR nhận dạng ảnh ngang).")

    # ---------- 6. ký tự ngoài char_dict ----------
    cd = data_root / "char_dict.txt"
    log("\n== 6. Ký tự ngoài char_dict.txt ==")
    if cd.exists():
        with open(cd, encoding="utf-8") as f:
            vocab = {l.rstrip("\r\n") for l in f if l.rstrip("\r\n")}
        for s in SPLITS:
            c = Counter(ch for r in samples.values() if r["split"] == s for ch in r["label"])
            oov = {ch: n for ch, n in c.items() if ch not in vocab}
            tot_ch = sum(c.values()) or 1
            log(f"{s:5s}: {len(oov)} ký tự lạ, chiếm {sum(oov.values()) / tot_ch:.3%} tổng ký tự; "
                f"phổ biến nhất: {Counter(oov).most_common(8)}")
    else:
        log("Không có char_dict.txt, bỏ qua")

    # ---------- 7. ghi file ----------
    for s in SPLITS:
        rows = sorted((r for r in samples.values() if r["split"] == s), key=lambda r: r["sample_id"])
        with open(out / f"manifest_{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if a.paddle:
            with open(out / f"paddle_{s}.txt", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(f"{r['image']}\t{r['label'].replace(chr(9), ' ')}\n")
    with open(out / "skipped.jsonl", "w", encoding="utf-8") as f:
        for r in skipped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log(f"\nKết luận: {'OK, không có vấn đề' if not problems else f'{problems} vấn đề cần xem lại'}")
    log(f"Thời gian chạy prepare_data: {time.time() - t0:.1f} giây")
    with open(out / "split_check.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print(f"\nĐã ghi vào {out}")


if __name__ == "__main__":
    main()
