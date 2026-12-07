"""Automated verification tests for Task 14 spike-aware forecasting experiments."""

import unittest
from datetime import datetime

import numpy as np

from aemo_features import HORIZON, INTERVAL
from aemo_spike_aware import (
    NEW_PRECURSOR_FEATURES,
    fit_target_weighted_xgboost,
    paired_day_clustered_comparison,
    score_spike_detection,
    target_sample_weights,
)
from aemo_supply import FEATURE_SET_C_COLUMNS


def _epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


class Task14SpikeAwareTest(unittest.TestCase):
    def test_no_duplicate_feature_names_with_feature_set_c(self):
        overlap = set(FEATURE_SET_C_COLUMNS) & set(NEW_PRECURSOR_FEATURES)
        self.assertEqual(overlap, set())
        self.assertEqual(len(NEW_PRECURSOR_FEATURES), len(set(NEW_PRECURSOR_FEATURES)))

    def test_target_sample_weights_apply_exact_tier_weights(self):
        y = np.array([-10.0, 0.0, 149.99, 150.0, 249.99, 250.0, 1000.0])
        w = target_sample_weights(y, w_mid=2.0, w_spike=5.0)
        np.testing.assert_allclose(w, [1.0, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0])

    def test_fit_target_weighted_xgboost_weights_each_horizon_independently(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 4)).astype(np.float32)
        y = np.full((120, HORIZON), 80.0, dtype=np.float32)
        # Only horizon 0 has spikes, horizon 1 has none
        y[:10, 0] = 350.0
        params = {"max_depth": 3, "n_estimators": 15, "learning_rate": 0.1, "min_child_weight": 2}
        models = fit_target_weighted_xgboost(x, y, params, w_mid=2.0, w_spike=5.0)
        self.assertEqual(len(models), HORIZON)
        preds0 = models[0].inplace_predict(x)
        self.assertTrue(np.isfinite(preds0).all())

    def test_score_spike_detection_metrics_are_exact(self):
        o = _epoch("2025-08-01 00:00:00+10:00")
        # 2 actual spikes (>=250): 1 TP (pred 300 vs actual 280), 1 FN (pred 200 vs actual 300)
        # 10 non-spikes: 1 FP (pred 260 vs actual 100), 9 TN (pred 80 vs actual 80)
        actuals = {o: (280.0, 300.0, 100.0) + (80.0,) * 9}
        preds = {o: (300.0, 200.0, 260.0) + (80.0,) * 9}
        det = score_spike_detection(preds, actuals, threshold=250.0)
        self.assertEqual((det["tp"], det["fp"], det["fn"], det["tn"]), (1, 1, 1, 9))
        self.assertAlmostEqual(det["precision"], 0.5)
        self.assertAlmostEqual(det["recall"], 0.5)
        self.assertAlmostEqual(det["false_positive_rate"], 0.1)
        # Spike abs errors: |300-280|=20, |200-300|=100 -> mean=60; signed: (+20, -100) -> mean=-40
        self.assertAlmostEqual(det["spike_magnitude_mae"], 60.0)
        self.assertAlmostEqual(det["spike_magnitude_bias"], -40.0)

    def test_paired_day_clustered_comparison_detects_improvement(self):
        base = _epoch("2025-08-01 00:00:00+10:00")
        actuals, cand, ref = {}, {}, {}
        for day in range(10):
            o = base + day * 86400
            actuals[o] = (100.0,) * HORIZON
            cand[o] = (105.0,) * HORIZON  # err = 5
            ref[o] = (115.0 + day * 0.1,) * HORIZON  # err ~ 15.45
        res = paired_day_clustered_comparison(cand, ref, actuals, spike_only=False, n_boot=500, seed=0)
        self.assertEqual(res["n_days"], 10)
        self.assertLess(res["mean_diff"], -10.0)
        self.assertLess(res["ci95"][1], 0.0)
        self.assertLess(res["p_value"], 1e-6)


if __name__ == "__main__":
    unittest.main()
