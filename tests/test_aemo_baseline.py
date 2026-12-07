import unittest

from aemo_baseline import predict_persistence
from aemo_evaluation import align_forecasts, compare_forecasts, score_mae


class PersistenceTest(unittest.TestCase):
    def test_predict_repeats_the_latest_eligible_price(self):
        inputs = {0: {"price_current": -40.5, "price_lag_5m": 8500.0}}
        self.assertEqual(predict_persistence(inputs), {0: (-40.5,) * 12})

    def test_overall_mae_and_each_horizon(self):
        predictions = {0: (-2.0,) * 11 + (14.0,)}
        actuals = {0: (0.0,) * 12}
        result = score_mae(predictions, actuals)
        self.assertEqual(result["overall_mae"], 3.0)
        self.assertEqual(result["mae_by_horizon"], [2.0] * 11 + [14.0])
        self.assertEqual(result["windows"], 1)

    def test_alignment_uses_exact_run_targets_and_a_recorded_issue_time(self):
        model = {origin: (90.0,) * 12 for origin in (0, 300, 600)}
        actuals = {origin: (75.0,) * 12 for origin in model}
        benchmark_rows = [
            *[(300, target, 43, float(step)) for step, target in enumerate(range(300, 3601, 300))],
            *[(600, target, None, 155.0) for target in range(600, 3901, 300)],
            *[(900, target, 645, 156.0) for target in range(900, 3901, 300)],
            (1200, 4200, 947, 882.0),
        ]
        paired = align_forecasts(model, benchmark_rows, actuals)
        self.assertEqual(paired["benchmark"], {0: tuple(float(step) for step in range(12))})
        self.assertEqual(paired["actuals"], {0: (75.0,) * 12})
        self.assertEqual(paired["issue_times"], {0: 43})
        self.assertEqual(paired["unmatched"], {300: "Missing AEMO issue time", 600: "Missing AEMO targets"})

    def test_comparison_only_scores_origins_covered_by_every_forecast(self):
        actuals = {origin: (0.0,) * 12 for origin in (0, 300, 600)}
        forecasts = {
            "one": {0: (100.0,) * 12, 300: (1.0,) * 12},
            "two": {300: (2.0,) * 12, 600: (100.0,) * 12},
        }
        comparison = compare_forecasts(forecasts, actuals)
        self.assertEqual([score["windows"] for score in comparison.values()], [1, 1])
        self.assertEqual([score["overall_mae"] for score in comparison.values()], [1.0, 2.0])
