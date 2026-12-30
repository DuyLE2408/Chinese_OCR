#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_evaluate_ar.py -- Bộ kiểm thử cho evaluate_ar.py.

Chạy:  python test_evaluate_ar.py
       (hoặc: python -m unittest test_evaluate_ar -v)

Không cần thư viện ngoài -- chỉ dùng unittest có sẵn của Python.

Các ca kiểm thử (theo checklist trong giao thức đánh giá):
  1. Dự đoán đúng hoàn toàn        -> AR = 100, S = D = I = 0
  2. Sai đúng một ký tự           -> S = 1
  3. Thiếu ký tự                  -> D tăng
  4. Thừa ký tự                   -> I tăng
  5. Dự đoán rỗng, GT khác rỗng    -> AR = 0
  6. File dự đoán thiếu mã mẫu     -> báo lỗi rõ ràng
  7. File dự đoán có mã trùng      -> báo lỗi
  8. Ground truth rỗng            -> không chia cho 0
  (+) Chuẩn hóa văn bản            -> full-width, khoảng trắng, hoa/thường
  (+) Cộng dồn nhiều mẫu (micro-average)
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluate_ar import (
    AlignStats,
    EvalError,
    MethodResult,
    NormConfig,
    read_jsonl_ids_text,
    score_method,
    score_pair,
)


class TestLevenshteinCounts(unittest.TestCase):
    """Ca 1-5: kiểm tra S/D/I trên từng cặp chuỗi."""

    # Cấu hình trung tính để test không phụ thuộc quy tắc chuẩn hóa.
    CFG = NormConfig(unicode_form="none", collapse_whitespace=False, case_sensitive=True)

    def test_1_perfect_match(self):
        """Ca 1: dự đoán đúng hoàn toàn -> AR = 100, S = D = I = 0."""
        st = score_pair("中文OCR", "中文OCR", self.CFG)
        self.assertEqual((st.subs, st.dels, st.ins), (0, 0, 0))
        self.assertEqual(st.n_ref, 5)
        self.assertAlmostEqual(st.ar, 100.0)

    def test_2_single_substitution(self):
        """Ca 2: sai đúng một ký tự -> S = 1, D = I = 0."""
        st = score_pair("中文OCR", "中日OCR", self.CFG)
        self.assertEqual(st.subs, 1)
        self.assertEqual(st.dels, 0)
        self.assertEqual(st.ins, 0)
        # AR = 100 * (1 - 1/5) = 80
        self.assertAlmostEqual(st.ar, 80.0)

    def test_3_deletion(self):
        """Ca 3: thiếu ký tự -> D tăng."""
        st = score_pair("中文OCR", "中文CR", self.CFG)
        self.assertEqual(st.dels, 1)
        self.assertEqual(st.subs, 0)
        self.assertEqual(st.ins, 0)
        self.assertAlmostEqual(st.ar, 80.0)

    def test_4_insertion(self):
        """Ca 4: thừa ký tự -> I tăng."""
        st = score_pair("中文OCR", "中文OCRX", self.CFG)
        self.assertEqual(st.ins, 1)
        self.assertEqual(st.subs, 0)
        self.assertEqual(st.dels, 0)
        # AR = 100 * (1 - 1/5) = 80
        self.assertAlmostEqual(st.ar, 80.0)

    def test_5_empty_prediction(self):
        """Ca 5: dự đoán rỗng, GT khác rỗng -> AR = 0 (toàn bộ là D)."""
        st = score_pair("中文OCR", "", self.CFG)
        self.assertEqual(st.dels, 5)
        self.assertEqual(st.n_ref, 5)
        self.assertAlmostEqual(st.ar, 0.0)

    def test_negative_ar_allowed(self):
        """Dự đoán thừa quá nhiều -> AR âm (không bị kẹp về 0)."""
        st = score_pair("中", "中文OCR", self.CFG)
        self.assertEqual(st.ins, 4)
        self.assertAlmostEqual(st.ar, 100.0 * (1 - 4 / 1))  # -300

    def test_mixed_errors(self):
        """Lỗi hỗn hợp: S=1, D=1, I=1 trên chuỗi dài 5 -> AR = 100*(1-3/5) = 40."""
        # ref: A B C D E ; hyp: A X C E F  -> B->X (S), D bị bỏ (D), F thêm (I)
        st = score_pair("ABCDE", "AXCEF", self.CFG)
        self.assertEqual((st.subs, st.dels, st.ins), (1, 1, 1))
        self.assertAlmostEqual(st.ar, 40.0)


class TestEmptyGroundTruth(unittest.TestCase):
    """Ca 8: ground truth rỗng -> không chia cho N = 0."""

    CFG = NormConfig(unicode_form="none", collapse_whitespace=False, case_sensitive=True)

    def test_empty_gt_empty_pred(self):
        st = score_pair("", "", self.CFG)
        self.assertEqual(st.n_ref, 0)
        self.assertAlmostEqual(st.ar, 100.0)

    def test_empty_gt_nonempty_pred(self):
        st = score_pair("", "abc", self.CFG)
        self.assertEqual(st.n_ref, 0)
        self.assertEqual(st.ins, 3)
        self.assertAlmostEqual(st.ar, 0.0)

    def test_score_method_skips_empty_gt(self):
        """Mẫu GT rỗng bị loại khỏi N nhưng được đếm vào skipped_empty_gt."""
        gt = {"a": "中文", "b": ""}
        pred = {"a": "中文", "b": "xyz"}
        results, _ = score_method("m", pred, gt, None, {}, self.CFG)
        all_r = next(r for r in results if r.split == "ALL")
        self.assertEqual(all_r.num_samples, 2)
        self.assertEqual(all_r.skipped_empty_gt, 1)
        self.assertEqual(all_r.n_ref, 2)          # chỉ mẫu 'a'
        self.assertAlmostEqual(all_r.ar, 100.0)


class TestNormalization(unittest.TestCase):
    """Quy tắc chuẩn hóa: full-width, khoảng trắng, hoa/thường."""

    def test_fullwidth_to_halfwidth_with_nfkc(self):
        cfg = NormConfig(unicode_form="NFKC")
        st = score_pair("ABC", "ＡＢＣ", cfg)  # dự đoán là full-width
        self.assertEqual(st.errors, 0)
        self.assertAlmostEqual(st.ar, 100.0)

    def test_fullwidth_kept_with_none(self):
        cfg = NormConfig(unicode_form="none")
        st = score_pair("ABC", "ＡＢＣ", cfg)
        self.assertEqual(st.subs, 3)

    def test_whitespace_collapsed(self):
        cfg = NormConfig(collapse_whitespace=True)
        st = score_pair("中文 OCR", "  中文   OCR  ", cfg)
        self.assertEqual(st.errors, 0)

    def test_whitespace_kept(self):
        cfg = NormConfig(collapse_whitespace=False)
        st = score_pair("中文 OCR", "中文  OCR", cfg)
        self.assertEqual(st.ins, 1)  # thừa 1 dấu cách

    def test_case_sensitive(self):
        cfg = NormConfig(case_sensitive=True)
        st = score_pair("OCR", "ocr", cfg)
        self.assertEqual(st.subs, 3)

    def test_case_insensitive(self):
        cfg = NormConfig(case_sensitive=False)
        st = score_pair("OCR", "ocr", cfg)
        self.assertEqual(st.errors, 0)


class TestAggregation(unittest.TestCase):
    """Cộng dồn theo micro-average (không phải trung bình AR từng mẫu)."""

    CFG = NormConfig(unicode_form="none", collapse_whitespace=False, case_sensitive=True)

    def test_micro_average(self):
        gt = {"a": "AAAA", "b": "BB"}
        pred = {"a": "AAAX", "b": "BB"}  # mẫu a: S=1/N=4 -> AR 75 ; mẫu b: AR 100
        results, _ = score_method("m", pred, gt, None, {}, self.CFG)
        all_r = next(r for r in results if r.split == "ALL")
        self.assertEqual(all_r.subs, 1)
        self.assertEqual(all_r.n_ref, 6)
        # micro: 100*(1-1/6) = 83.33 ; macro sẽ là (75+100)/2 = 87.5
        self.assertAlmostEqual(all_r.ar, 100.0 * (1 - 1 / 6))
        self.assertNotAlmostEqual(all_r.ar, 87.5)

    def test_split_by_h_r(self):
        gt = {"a": "中文", "b": "中文", "c": "中文"}
        pred = {"a": "中文", "b": "中", "c": "中文"}
        splits = {"a": "H", "b": "R", "c": "R"}
        results, _ = score_method("m", pred, gt, None, splits, self.CFG)
        by_split = {r.split: r for r in results}
        self.assertAlmostEqual(by_split["H"].ar, 100.0)
        self.assertAlmostEqual(by_split["R"].ar, 100.0 * (1 - 1 / 4))  # R: 1 lỗi / 4 ký tự


class TestFileValidation(unittest.TestCase):
    """Ca 6-7: lỗi dữ liệu đầu vào phải báo rõ ràng."""

    CFG = NormConfig()

    def _write_jsonl(self, lines: list[dict]) -> Path:
        tmp = Path(tempfile.mkdtemp()) / "pred.jsonl"
        tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
        return tmp

    def test_duplicate_id(self):
        """Ca 7: file dự đoán có mã mẫu trùng -> EvalError."""
        path = self._write_jsonl([{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
        with self.assertRaises(EvalError) as ctx:
            read_jsonl_ids_text(path, "Dự đoán")
        self.assertIn("trùng", str(ctx.exception))

    def test_missing_field(self):
        path = self._write_jsonl([{"id": "a", "txt": "x"}])
        with self.assertRaises(EvalError):
            read_jsonl_ids_text(path, "Dự đoán")

    def test_missing_prediction_id(self):
        """Ca 6: thiếu mã mẫu so với danh sách test -> EvalError nêu rõ id."""
        gt = {"a": "中文", "b": "中文"}
        pred = {"a": "中文"}  # thiếu 'b'
        with self.assertRaises(EvalError) as ctx:
            score_method("m", pred, gt, ["a", "b"], {}, self.CFG)
        self.assertIn("thiếu dự đoán", str(ctx.exception))
        self.assertIn("b", str(ctx.exception))

    def test_missing_prediction_allowed(self):
        """Với strict_missing=False thì mẫu thiếu được tính là dự đoán rỗng."""
        gt = {"a": "中文", "b": "中文"}
        pred = {"a": "中文"}
        results, _ = score_method("m", pred, gt, ["a", "b"], {}, self.CFG, strict_missing=False)
        all_r = next(r for r in results if r.split == "ALL")
        self.assertEqual(all_r.dels, 2)  # 'b' bị coi là rỗng -> 2 ký tự bỏ sót
        self.assertAlmostEqual(all_r.ar, 100.0 * (1 - 2 / 4))

    def test_unknown_id(self):
        """Mã lạ (không có trong danh sách test) -> EvalError."""
        gt = {"a": "中文"}
        pred = {"a": "中文", "zzz": "中文"}
        with self.assertRaises(EvalError) as ctx:
            score_method("m", pred, gt, ["a"], {}, self.CFG)
        self.assertIn("mã lạ", str(ctx.exception))


class TestMethodResultFormula(unittest.TestCase):
    """Kiểm tra công thức AR trên bảng tổng hợp."""

    def test_formula(self):
        r = MethodResult(method="m", split="ALL", num_samples=3,
                         subs=2, dels=1, ins=3, n_ref=20)
        self.assertAlmostEqual(r.ar, 100.0 * (1 - 6 / 20))  # 70

    def test_zero_n(self):
        r = MethodResult(method="m", split="ALL", num_samples=0)
        self.assertAlmostEqual(r.ar, 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
