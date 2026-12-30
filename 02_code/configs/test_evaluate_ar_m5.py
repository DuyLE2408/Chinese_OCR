#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_evaluate_ar_m5.py -- Bộ kiểm thử cho evaluate_ar_m5.py (format M5HisDoc).

Chạy:  python test_evaluate_ar_m5.py
       (hoặc: python -m unittest test_evaluate_ar_m5 -v)

Mô phỏng đúng dữ liệu thật của nhóm:
    - Ground truth = manifest M5HisDoc: {"sample_id", "label", "subset", ...}
    - Dự đoán     = {"sample_id", "pred", "score"}
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluate_ar_m5 import (
    EvalError,
    NormConfig,
    read_manifest,
    read_predictions,
    score_method,
    score_pair,
)


def make_manifest(samples: list[dict]) -> Path:
    """Ghi một manifest tạm từ danh sách các dict mẫu."""
    path = Path(tempfile.mkdtemp()) / "manifest.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return path


def make_predictions(samples: list[dict]) -> Path:
    """Ghi một file dự đoán tạm."""
    path = Path(tempfile.mkdtemp()) / "pred.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return path


class TestReadManifest(unittest.TestCase):
    """Kiểm tra đọc manifest: trường bắt buộc, subset, id trùng."""

    def test_read_ok(self):
        path = make_manifest([
            {"sample_id": "H_x_1", "label": "abc", "subset": "H"},
            {"sample_id": "R_x_1", "label": "def", "subset": "R"},
        ])
        labels, subsets = read_manifest(path)
        self.assertEqual(labels["H_x_1"], "abc")
        self.assertEqual(subsets["R_x_1"], "R")

    def test_missing_sample_id(self):
        path = make_manifest([{"label": "abc", "subset": "H"}])
        with self.assertRaises(EvalError) as ctx:
            read_manifest(path)
        self.assertIn("sample_id", str(ctx.exception))

    def test_bad_subset(self):
        path = make_manifest([{"sample_id": "x", "label": "abc", "subset": "X"}])
        with self.assertRaises(EvalError):
            read_manifest(path)

    def test_duplicate_id(self):
        path = make_manifest([
            {"sample_id": "H_x_1", "label": "abc", "subset": "H"},
            {"sample_id": "H_x_1", "label": "def", "subset": "H"},
        ])
        with self.assertRaises(EvalError) as ctx:
            read_manifest(path)
        self.assertIn("trùng", str(ctx.exception))


class TestReadPredictions(unittest.TestCase):
    """Kiểm tra đọc file dự đoán."""

    def test_read_ok(self):
        path = make_predictions([
            {"sample_id": "H_x_1", "pred": "abc", "score": 0.9},
        ])
        preds = read_predictions(path)
        self.assertEqual(preds["H_x_1"], "abc")

    def test_missing_sample_id(self):
        path = make_predictions([{"pred": "abc"}])
        with self.assertRaises(EvalError) as ctx:
            read_predictions(path)
        self.assertIn("sample_id", str(ctx.exception))

    def test_duplicate_id(self):
        path = make_predictions([
            {"sample_id": "H_x_1", "pred": "abc"},
            {"sample_id": "H_x_1", "pred": "def"},
        ])
        with self.assertRaises(EvalError) as ctx:
            read_predictions(path)
        self.assertIn("trùng", str(ctx.exception))

    def test_empty_pred_allowed(self):
        path = make_predictions([{"sample_id": "H_x_1", "pred": ""}])
        preds = read_predictions(path)
        self.assertEqual(preds["H_x_1"], "")


class TestScoringM5(unittest.TestCase):
    """Chấm điểm trên manifest mẫu (cấu hình chuẩn hóa trung tính)."""

    CFG = NormConfig(unicode_form="none", collapse_whitespace=False, case_sensitive=True)

    def setUp(self):
        self.manifest = make_manifest([
            {"sample_id": "H_a", "label": "史记", "subset": "H"},
            {"sample_id": "H_b", "label": "富辰", "subset": "H"},
            {"sample_id": "R_a", "label": "中文OCR", "subset": "R"},
            {"sample_id": "R_b", "label": "", "subset": "R"},  # GT rỗng
        ])
        self.labels, self.subsets = read_manifest(self.manifest)

    def _score(self, preds: dict, strict=True):
        return score_method("m", preds, self.labels, self.subsets, None, self.CFG, strict)

    def test_perfect(self):
        preds = {"H_a": "史记", "H_b": "富辰", "R_a": "中文OCR", "R_b": ""}
        results, details = self._score(preds)
        by = {r.split: r for r in results}
        self.assertEqual(by["ALL"].subs, 0)
        self.assertEqual(by["ALL"].n_ref, 9)  # 史记(2) + 富辰(2) + 中文OCR(5)
        self.assertAlmostEqual(by["ALL"].ar, 100.0)
        self.assertEqual(by["H"].num_samples, 2)
        self.assertEqual(by["R"].num_samples, 2)

    def test_gt_empty_skipped(self):
        """GT rỗng bị loại khỏi N nhưng được đếm."""
        preds = {"H_a": "史记", "H_b": "富辰", "R_a": "中文OCR", "R_b": "xyz"}
        results, _ = self._score(preds)
        by = {r.split: r for r in results}
        self.assertEqual(by["ALL"].skipped_empty_gt, 1)
        self.assertEqual(by["ALL"].n_ref, 9)  # chỉ 3 mẫu có N
        self.assertAlmostEqual(by["ALL"].ar, 100.0)

    def test_missing_prediction_strict(self):
        """Thiếu dự đoán -> báo lỗi nêu rõ id."""
        preds = {"H_a": "史记", "H_b": "富辰", "R_a": "中文OCR"}
        with self.assertRaises(EvalError) as ctx:
            self._score(preds)
        self.assertIn("R_b", str(ctx.exception))

    def test_missing_prediction_allowed(self):
        preds = {"H_a": "史记", "H_b": "富辰", "R_a": "中文OCR"}
        results, _ = self._score(preds, strict=False)
        by = {r.split: r for r in results}
        self.assertEqual(by["ALL"].dels, 0)  # GT của R_b rỗng -> không thêm D

    def test_extra_prediction_id(self):
        """Mã lạ trong dự đoán -> báo lỗi."""
        preds = {"H_a": "史记", "H_b": "富辰", "R_a": "中文OCR", "R_b": "", "ZZZ": "lạ"}
        with self.assertRaises(EvalError) as ctx:
            self._score(preds)
        self.assertIn("mã lạ", str(ctx.exception))

    def test_skip_labels(self):
        """Mẫu có nhãn '###' vẫn được liệt kê nhưng theo giao thức sẽ được
        xử lý ở tầng chuẩn bị (crop_lines.py). Tại đây nó chấm bình thường."""
        manifest2 = make_manifest([
            {"sample_id": "H_x", "label": "###", "subset": "H"},
            {"sample_id": "R_x", "label": "中文", "subset": "R"},
        ])
        labels, subsets = read_manifest(manifest2)
        results, _ = score_method("m", {"H_x": "###", "R_x": "中文"}, labels, subsets, None, self.CFG)
        by = {r.split: r for r in results}
        self.assertEqual(by["ALL"].n_ref, 5)  # 3 + 2
        self.assertAlmostEqual(by["ALL"].ar, 100.0)


class TestNormalizationM5(unittest.TestCase):
    """Chuẩn hóa áp dụng đúng trên format M5."""

    def test_nfkc_fullwidth(self):
        cfg = NormConfig(unicode_form="NFKC")
        st = score_pair("ABC", "ＡＢＣ", cfg)
        self.assertEqual(st.errors, 0)

    def test_whitespace_collapse(self):
        cfg = NormConfig(collapse_whitespace=True)
        st = score_pair("中文 OCR", "  中文  OCR  ", cfg)
        self.assertEqual(st.errors, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
