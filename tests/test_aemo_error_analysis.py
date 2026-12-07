"""Automated verification tests for Task 12 error analysis."""

import unittest
from datetime import datetime

from aemo_error_analysis import (
    PRICE_REGIMES,
    analyse_five_minute_discrepancy,
    analyse_hourly_patterns,
    analyse_price_regimes,
    analyse_price_volatility,
    classify_bin,
)
from aemo_features import HORIZON, INTERVAL


def _epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


class Task12ErrorAnalysisTest(unittest.TestCase):
    def test_price_regime_contributions_sum_to_100_percent(self):
        o1 = _epoch("2026-12-01 00:00:00+10:00")
        o2 = _epoch("2026-12-01 01:00:00+10:00")
        # o1 has negative and normal targets; o2 has high and spike targets
        actuals = {
            o1: (-5.0,) * 6 + (50.0,) * 6,
            o2: (180.0,) * 6 + (280.0,) * 6,
        }
        forecasts = {
            "AEMO": {o1: (0.0,) * 6 + (60.0,) * 6, o2: (170.0,) * 6 + (260.0,) * 6},
            "Chronos-2 C": {o1: (-4.0,) * 6 + (55.0,) * 6, o2: (160.0,) * 6 + (240.0,) * 6},
        }
        rows = analyse_price_regimes(forecasts, actuals)
        self.assertEqual([r["regime"] for r in rows], [r[0] for r in PRICE_REGIMES])
        self.assertEqual(sum(r["samples"] for r in rows), 2 * HORIZON)
        self.assertAlmostEqual(sum(r["sample_share_pct"] for r in rows), 100.0)
        for model in forecasts:
            self.assertAlmostEqual(sum(r["error_contribution_pct"][model] for r in rows), 100.0)
        # Negative regime: AEMO error=5, Chronos error=1 -> +80% improvement
        self.assertAlmostEqual(rows[0]["mae"]["AEMO"], 5.0)
        self.assertAlmostEqual(rows[0]["mae"]["Chronos-2 C"], 1.0)
        self.assertAlmostEqual(rows[0]["vs_aemo_pct"]["Chronos-2 C"], 80.0)

    def test_hourly_patterns_groups_by_target_hour_aest(self):
        # Origin 23:55 has all 12 targets in hour 00 (00:00..00:55)
        origin = _epoch("2026-11-30 23:55:00+10:00")
        actuals = {origin: (100.0,) * HORIZON}
        forecasts = {
            "AEMO": {origin: (110.0,) * HORIZON},
            "XGBoost C": {origin: (105.0,) * HORIZON},
        }
        rows = analyse_hourly_patterns(forecasts, actuals)
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows[0]["samples"], HORIZON)
        self.assertEqual(rows[0]["best_model"], "XGBoost C")
        self.assertAlmostEqual(rows[0]["vs_aemo_pct"]["XGBoost C"], 50.0)
        self.assertEqual(rows[23]["samples"], 0)
        self.assertIsNone(rows[23]["mae"]["AEMO"])

    def test_volatility_analysis_classifies_step_and_window_range(self):
        origin = _epoch("2026-12-01 05:00:00+10:00")
        # Actuals jump by +60 on step 0, then stay flat (step change 0) -> window range = 0, step0 delta = 60
        prices = {origin: (40.0, origin - 297)}
        for step in range(1, HORIZON + 1):
            prices[origin + step * INTERVAL] = (100.0, origin + step * INTERVAL - 297)
        actuals = {origin: (100.0,) * HORIZON}
        forecasts = {
            "AEMO": {origin: (90.0,) * HORIZON},
            "Chronos-2 C": {origin: (95.0,) * HORIZON},
        }
        vol = analyse_price_volatility(forecasts, actuals, prices)
        step_by_bucket = {r["bucket"]: r for r in vol["by_step_change"]}
        self.assertEqual(step_by_bucket["Sharp jump (>= 50)"]["samples"], 1)
        self.assertEqual(step_by_bucket["Stable (< 5)"]["samples"], 11)
        range_by_bucket = {r["bucket"]: r for r in vol["by_window_range"]}
        self.assertEqual(range_by_bucket["Stable (< 15)"]["windows"], 1)

    def test_five_minute_discrepancy_decomposition_is_exact(self):
        o1 = _epoch("2026-12-01 10:00:00+10:00")
        # Origin price = 100 (ready at o1 + 3 s -> not eligible at o1), actual 5m = 110
        # Buffered persistence predicts 90 (err=20), unbuffered persistence predicts 100 (err=10), AEMO predicts 105 (err=5)
        prices = {o1: (100.0, o1 - 297)}
        actuals = {o1: (110.0,) + (100.0,) * (HORIZON - 1)}
        forecasts = {
            "Persistence": {o1: (90.0,) * HORIZON},
            "AEMO": {o1: (105.0,) * HORIZON},
            "Chronos-2 C": {o1: (95.0,) * HORIZON},
            "XGBoost C": {o1: (94.0,) * HORIZON},
        }
        issue_times = {o1: o1 + 40}
        res = analyse_five_minute_discrepancy(forecasts, actuals, prices, issue_times)
        self.assertEqual(res["origin_slot_eligible_at_origin"], 0)
        self.assertEqual(res["origin_ready_delay_seconds"]["median"], 3)
        decomp = res["gap_decomposition_vs_persistence"]
        # Total gap = 20 - 5 = 15; lag = 20 - 10 = 10 (66.67%); residual = 10 - 5 = 5 (33.33%)
        self.assertAlmostEqual(decomp["total_gap_aud_mwh"], 15.0)
        self.assertAlmostEqual(decomp["availability_lag_component_aud_mwh"], 10.0)
        self.assertAlmostEqual(decomp["residual_non_lag_component_aud_mwh"], 5.0)
        self.assertAlmostEqual(
            decomp["availability_lag_share_pct"] + decomp["residual_non_lag_share_pct"], 100.0
        )

    def test_classify_bin_boundaries(self):
        self.assertEqual(classify_bin(-0.01, PRICE_REGIMES), "Negative (< 0)")
        self.assertEqual(classify_bin(0.0, PRICE_REGIMES), "Normal (0–150)")
        self.assertEqual(classify_bin(150.0, PRICE_REGIMES), "High (150–250)")
        self.assertEqual(classify_bin(250.0, PRICE_REGIMES), "Spike (>= 250)")


if __name__ == "__main__":
    unittest.main()
