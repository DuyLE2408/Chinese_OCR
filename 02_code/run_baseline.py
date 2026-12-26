#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_baseline.py - TV1: chạy PP-OCRv6 gốc (chỉ recognition) trên ảnh dòng đã cắt.

Hai chế độ:
  1) Chọn cách xoay dòng dọc bằng tập VAL (không dùng test):
       python run_baseline.py --config baseline_config.yaml --calibrate
     In CER của 3 cách (none / ccw / cw). Điền cách tốt nhất vào `rotate` trong config.
  2) Chạy baseline trên manifest trong config (thường là test):
       python run_baseline.py --config baseline_config.yaml
     Ghi file `output` trong config, mỗi dòng {"sample_id","subset","page_id","line_id","pred","score"}.
     Chạy được nhiều lần: mẫu đã có kết quả sẽ được bỏ qua (phòng khi Colab ngắt giữa chừng).
     Cạnh file kết quả có <output>.meta.json ghi cấu hình, phiên bản thư viện và thời gian chạy.
"""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROTATE_MODES = ("none", "ccw", "cw")


# ---------------- tiện ích ----------------
def read_manifest(path, subsets=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                if not subsets or r["subset"] in subsets:
                    rows.append(r)
    return rows


def load_image(path, rotate, thr):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if rotate != "none" and w > 0 and h / w >= thr:
        code = cv2.ROTATE_90_COUNTERCLOCKWISE if rotate == "ccw" else cv2.ROTATE_90_CLOCKWISE
        img = cv2.rotate(img, code)
    return img


def field(res, key):
    """Kết quả của paddleocr 3.x truy cập được như dict; dự phòng qua .json['res']."""
    try:
        return res[key]
    except Exception:
        return res.json["res"][key]


def recognize(model, imgs, batch_size):
    out = list(model.predict(input=imgs, batch_size=batch_size))
    if len(out) != len(imgs):
        raise RuntimeError(f"số kết quả {len(out)} khác số ảnh {len(imgs)}")
    return [(str(field(r, "rec_text")), float(field(r, "rec_score")), None) for r in out]


def infer_rows(model, rows, lines_root, rotate, thr, batch_size):
    """Sinh (chunk, kết quả) theo từng lô; kết quả mỗi mẫu là (pred, score, lỗi hoặc None)."""
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        res = [None] * len(chunk)
        imgs, idx = [], []
        for j, r in enumerate(chunk):
            try:
                img = load_image(lines_root / r["image"], rotate, thr)
            except Exception:
                img = None
            if img is None:
                res[j] = ("", 0.0, "không đọc được ảnh")
            else:
                imgs.append(img)
                idx.append(j)
        if imgs:
            try:
                preds = recognize(model, imgs, batch_size)
            except Exception:
                preds = []
                for im in imgs:               # lô lỗi: thử từng ảnh để cô lập ảnh hỏng
                    try:
                        preds.append(recognize(model, [im], 1)[0])
                    except Exception as e:
                        preds.append(("", 0.0, f"lỗi mô hình: {e}"))
            for j, p in zip(idx, preds):
                res[j] = p
        yield chunk, res


def sample_rows(rows, n):
    """Lấy n dòng (page_id, line_id) cố định (seed 0). Các subset R/H dùng CHUNG cùng bộ khóa
    nên so sánh R với H là so sánh cặp cùng một dòng."""
    by_subset = {}
    for r in rows:
        by_subset.setdefault(r["subset"], set()).add((r["page_id"], r["line_id"]))
    keys = sorted(set.intersection(*by_subset.values()))
    picked = set(random.Random(0).sample(keys, min(n, len(keys))))
    return [r for r in rows if (r["page_id"], r["line_id"]) in picked]


def lev(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lib_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


# ---------------- chế độ 1: chọn cách xoay ----------------
def calibrate(model, cfg, lines_root):
    rows = read_manifest(cfg["val_manifest"], cfg.get("subsets"))
    n = min(int(cfg.get("calibrate_lines", 500)), len(rows))
    rows = random.Random(0).sample(rows, n)
    thr, bs = float(cfg["rotate_threshold"]), int(cfg["batch_size"])
    print(f"Chọn cách xoay trên {n} dòng ngẫu nhiên của tập val (seed 0)")
    results = {}
    for mode in ROTATE_MODES:
        t0 = time.time()
        err = tot = exact = bad = 0
        for chunk, res in infer_rows(model, rows, lines_root, mode, thr, bs):
            for r, (pred, _score, e) in zip(chunk, res):
                bad += e is not None
                err += lev(pred, r["label"])
                tot += len(r["label"])
                exact += pred == r["label"]
        results[mode] = {"CER": err / max(tot, 1), "exact_match": exact / n, "errors": bad,
                         "seconds": round(time.time() - t0, 1)}
        print(f"  {mode:5s} CER={results[mode]['CER']:.4f}  khớp-cả-dòng={results[mode]['exact_match']:.4f}"
              f"  lỗi={bad}  ({results[mode]['seconds']}s)")
    best = min(results, key=lambda m: results[m]["CER"])
    print(f"=> CER thấp nhất: rotate: {best}. Hãy ghi `rotate: {best}` vào config.")
    out = Path(cfg["output"]).parent / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_lines": n, "results": results, "best": best},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {out}")


# ---------------- chế độ 2: chạy baseline ----------------
def run(model, cfg, lines_root, limit):
    rows = read_manifest(cfg["manifest"], cfg.get("subsets"))
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    n_sample = int(cfg.get("sample_per_subset") or 0)
    if n_sample > 0:
        rows = sample_rows(rows, n_sample)
        sm = out.parent / (out.stem + "_sample_manifest.jsonl")   # TV3 chỉ chấm trên các mẫu này
        sm.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"Lấy mẫu cố định {n_sample} dòng mỗi subset -> {len(rows)} mẫu. Danh sách: {sm}")
    if limit:
        rows = rows[:limit]

    done, kept = set(), []
    if out.exists():                                    # tiếp tục từ lần chạy trước
        bad = 0
        with open(out, encoding="utf-8") as f:
            for ln in f:
                try:
                    done.add(json.loads(ln)["sample_id"])
                    kept.append(ln if ln.endswith("\n") else ln + "\n")
                except Exception:
                    bad += 1                            # dòng cuối bị cắt dở
        if bad:
            out.write_text("".join(kept), encoding="utf-8")
    todo = [r for r in rows if r["sample_id"] not in done]
    print(f"Manifest: {len(rows)} mẫu | đã có: {len(done)} | cần chạy: {len(todo)}")
    print(f"Cấu hình: {cfg['model_name']} | rotate={cfg['rotate']} (ngưỡng {cfg['rotate_threshold']}) "
          f"| batch={cfg['batch_size']}")

    t0, n_done, n_err = time.time(), 0, 0
    thr, bs = float(cfg["rotate_threshold"]), int(cfg["batch_size"])
    with open(out, "a", encoding="utf-8") as fo:
        for k, (chunk, res) in enumerate(infer_rows(model, todo, lines_root, cfg["rotate"], thr, bs), 1):
            for r, (pred, score, e) in zip(chunk, res):
                rec = {"sample_id": r["sample_id"], "subset": r["subset"], "page_id": r["page_id"],
                       "line_id": r["line_id"], "pred": pred, "score": round(score, 6)}
                if e:
                    rec["error"] = e
                    n_err += 1
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            n_done += len(chunk)
            if k % 20 == 0 or n_done == len(todo):
                speed = n_done / max(time.time() - t0, 1e-9)
                eta = (len(todo) - n_done) / max(speed, 1e-9)
                print(f"  {n_done}/{len(todo)} | {speed:.1f} dòng/giây | còn khoảng {eta / 60:.1f} phút", flush=True)

    elapsed = time.time() - t0
    meta_path = Path(str(out) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
    meta["config"] = cfg
    meta["versions"] = {"paddleocr": lib_version("paddleocr"), "paddlepaddle": lib_version("paddlepaddle"),
                        "paddlepaddle-gpu": lib_version("paddlepaddle-gpu"),
                        "opencv": cv2.__version__}
    meta["runs"].append({"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                         "samples": n_done, "errors": n_err, "seconds": round(elapsed, 1)})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong lần chạy này: {n_done} mẫu, {n_err} lỗi, {elapsed / 60:.1f} phút. Ghi vào {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--calibrate", action="store_true", help="chọn cách xoay bằng tập val")
    ap.add_argument("--limit", type=int, help="chỉ chạy N mẫu đầu (để thử nhanh)")
    a = ap.parse_args()

    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["rotate"] not in ROTATE_MODES:
        raise SystemExit(f"rotate phải là một trong {ROTATE_MODES}")
    lines_root = Path(cfg["lines_root"])

    from paddleocr import TextRecognition        # nạp muộn để --help chạy nhanh
    model = TextRecognition(model_name=cfg["model_name"])

    if a.calibrate:
        calibrate(model, cfg, lines_root)
    else:
        run(model, cfg, lines_root, a.limit)


if __name__ == "__main__":
    main()
