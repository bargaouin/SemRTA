"""Protocol and resume checks; these are not measured speech experiments."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("frozen_study", Path(__file__).resolve().parents[1] / "scripts/run_frozen_v2_study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class FrozenStudyTests(unittest.TestCase):
    def test_strong_pooled_baseline_and_all_nine_ablations_remain(self):
        methods = study.comparison_methods()
        self.assertEqual(len(methods), 19)
        self.assertIn("pooled_map_filtered", methods)
        self.assertIn("asr_top1_filtered", methods)
        self.assertTrue(set(study.ABLATIONS) <= set(methods))
        self.assertEqual(methods["pooled_map_filtered"].selection, "top1")

    def test_raw_top1_never_sees_later_hypotheses(self):
        row = {"hypotheses": [{"contract": None}, {"contract": {"goal": "D"}}]}
        first = study.input_for_method(row, "asr_top1_filtered")
        self.assertEqual(first["hypotheses"], [{"contract": None}])
        self.assertEqual(len(row["hypotheses"]), 2)
        self.assertIs(study.input_for_method(row, "pooled_map_filtered"), row)

    def test_checkpoint_rejects_duplicate_or_foreign_comparisons(self):
        rows = [{"id": "one", "method": "semrta"}]
        done, expected = study.validate_episode_pairs(rows, [{"id": "one"}], ["semrta", "pooled_map_filtered"])
        self.assertEqual(len(expected-done), 1)
        with self.assertRaises(ValueError):
            study.validate_episode_pairs(rows+rows, [{"id": "one"}], ["semrta"])
        with self.assertRaises(ValueError):
            study.validate_episode_pairs(rows, [{"id": "another"}], ["semrta"])


if __name__ == "__main__":
    unittest.main()
