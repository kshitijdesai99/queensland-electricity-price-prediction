import unittest
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev

from aemo_features import iter_feature_set_a, summarise_feature_set_a


class FeatureSetATest(unittest.TestCase):
    def setUp(self):
        aest = timezone(timedelta(hours=10))
        self.origin = int(datetime(2026, 1, 5, tzinfo=aest).timestamp())
        self.prices = {
            self.origin + step * 300: (float(step), self.origin + step * 300 - 297)
            for step in range(-288, 13)
        }

    def test_features_use_exact_lags_and_latest_contiguous_rolling_prices(self):
        self.prices[self.origin - 300] = (-30.0, self.origin - 597)
        self.prices[self.origin - 3600] = (24_000.0, self.origin - 3897)
        self.prices[self.origin] = (50.0, self.origin - 299)
        row, = iter_feature_set_a(self.prices)
        deviation = row.pop("price_std_60m")
        self.assertEqual(
            row,
            {
                "prediction_at": "2026-01-05 00:00:00+10:00",
                "price_current": -30.0,
                "price_lag_5m": -30.0,
                "price_lag_15m": -3.0,
                "price_lag_30m": -6.0,
                "price_lag_60m": 24_000.0,
                "price_lag_24h": -288.0,
                "price_mean_60m": mean([24_000.0, *range(-11, -1), -30.0]),
                "hour_of_day": 0,
                "day_of_week": 0,
            },
        )
        self.assertAlmostEqual(deviation, pstdev([24_000.0, *range(-11, -1), -30.0]))

    def test_exact_buffer_boundary_permits_current_price_and_late_targets(self):
        self.prices[self.origin] = (42.0, self.origin - 300)
        self.prices[self.origin + 300] = (2000.0, self.origin + 601)
        self.prices[self.origin + 600] = (25_000.0, self.origin - 300)
        row, = iter_feature_set_a(self.prices)
        self.assertEqual(row["price_current"], 42.0)
        self.assertAlmostEqual(row["price_mean_60m"], mean([*range(-11, 0), 42.0]))
        self.assertEqual(summarise_feature_set_a(self.prices)["usable_with_late_targets"], 1)

    def test_missing_slots_and_late_inputs_are_not_replaced(self):
        for lag, defect in ((7, None), (288, "late"), (1, "buffer"), (-7, None)):
            with self.subTest(lag=lag, defect=defect):
                prices = self.prices.copy()
                slot = self.origin - lag * 300
                if defect is None:
                    del prices[slot]
                else:
                    prices[slot] = (50.0, slot + (301 if defect == "late" else 1))
                self.assertEqual(list(iter_feature_set_a(prices)), [])
