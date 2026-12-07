"""Automated verification tests for Task 15 final spike-aware model evaluation."""

import json
import unittest

from aemo_final_eval import FINAL_EVAL_PATH, LOCKED_W_MID, LOCKED_W_SPIKE, MODEL_ORDER


class Task15FinalEvalTest(unittest.TestCase):
    def test_locked_experiment3_configuration(self):
        self.assertEqual(LOCKED_W_MID, 1.5)
        self.assertEqual(LOCKED_W_SPIKE, 2.0)

    def test_final_report_structure_and_common_windows(self):
        self.assertTrue(FINAL_EVAL_PATH.exists(), "Run aemo_final_eval.py before testing report structure")
        report = json.loads(FINAL_EVAL_PATH.read_text())
        self.assertEqual(report["locked_config"]["feature_count"], 59)
        self.assertFalse(report["locked_config"]["additional_tuning"])
        self.assertEqual(report["november"]["evaluation_type"], "validation")
        self.assertEqual(report["december"]["evaluation_type"], "retrospective")
        self.assertEqual(report["november"]["common_windows"], 8619)
        self.assertEqual(report["december"]["common_windows"], 1634)
        for split in ("november", "december"):
            self.assertEqual(set(report[split]["scores"].keys()), set(MODEL_ORDER))
            for m in MODEL_ORDER:
                self.assertEqual(len(report[split]["scores"][m]["mae_by_horizon"]), 12)


if __name__ == "__main__":
    unittest.main()
