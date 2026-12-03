"""Regression checks for the corrected comparison's research semantics."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import unittest
from semrta.contracts import Contract
from semrta.methods import METHODS
from semrta.simulation import decide
from semrta.uncertainty import compile_candidates

spec = importlib.util.spec_from_file_location("v2_audit", Path(__file__).resolve().parents[1] / "scripts/audit_parser_v2_results.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EvaluationAuditTests(unittest.TestCase):
    def test_pooled_map_retains_stronger_all_hypothesis_baseline(self):
        row = {"hypotheses": [
            {"text": "Go to station B.", "score": -.1, "contract": Contract("B").to_dict()},
            {"text": "Go to station D.", "score": -.2, "contract": Contract("D").to_dict()},
            {"text": "go to station D.", "score": -.3, "contract": Contract("D").to_dict()}]}
        self.assertEqual(compile_candidates(row).contracts[0].goal, "D")
        first = module.top1_input(row)
        self.assertEqual(compile_candidates(first).contracts[0].goal, "B")
        self.assertEqual(len(row["hypotheses"]), 3)

    def test_invalid_first_hypothesis_holds_without_valid_second_fallback(self):
        row = {"truth": Contract("D").to_dict(), "hypotheses": [
            {"text": "unsupported", "score": -.1, "contract": None},
            {"text": "Go to station D.", "score": -.2, "contract": Contract("D").to_dict()}]}
        result = decide(module.top1_input(row), METHODS["one_best"], None, None)
        self.assertIsNone(result.safety)
        self.assertEqual(result.reason, "empty_set")
        self.assertTrue(result.asks)

    def test_input_identity_checks_reject_changed_truth_or_asr_scores(self):
        row = {"id": "one", "truth": {"goal": "D"},
               "hypotheses": [{"text": "Go to station D.", "score": -.1}]}
        changed = {**row, "truth": {"goal": "B"}}
        with self.assertRaisesRegex(ValueError, "truth"):
            module.assert_source_preserved([row], [changed])
        changed = {**row, "hypotheses": [{"text": "Go to station D.", "score": -.2}]}
        with self.assertRaisesRegex(ValueError, "ASR hypothesis"):
            module.assert_source_preserved([row], [changed])


if __name__ == "__main__":
    unittest.main()
