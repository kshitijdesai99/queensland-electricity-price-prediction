import unittest

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from aemo_arima import predict_arima, price_grid


class ArimaTest(unittest.TestCase):
    def test_grid_preserves_missing_slots_and_excludes_late_updates(self):
        values, available = price_grid(
            {0: (-25.0, -297), 600: (19_000.0, 900), 900: (20_000.0, 1201)},
            0,
            900,
        )
        np.testing.assert_equal(values, [-25.0, np.nan, 19_000.0, np.nan])
        np.testing.assert_equal(available, [3, np.inf, 1_200, np.inf])

    def test_fixed_state_forecast_matches_direct_as_of_filtering_with_delayed_data(self):
        slots = np.arange(0, 150 * 300, 300)
        prices = {int(slot): (float(60 + np.sin(slot / 700)), int(slot) - 297) for slot in slots}
        prices[slots[119]] = (230.0, slots[119] + 300)
        prices[slots[120]] = (-120.0, slots[120] - 300)
        prices[slots[121]] = (9000.0, slots[121] + 301)
        prices.pop(slots[124])
        values, available = price_grid(prices, int(slots[0]), int(slots[-1]))
        origins = slots[119:126]
        for order, trend, params in (
            ((1, 0, 0), "c", [12.0, 0.8, 4.0]),
            ((1, 1, 1), "n", [0.35, 0.25, 4.0]),
        ):
            with self.subTest(order=order):
                initial = SARIMAX(values[:110, None], order=order, trend=trend).filter(params)
                forecasts = predict_arima(initial, values, available, int(slots[0]), origins)
                for origin in origins:
                    end = int(origin // 300) + 1
                    as_of = np.where(available[:end] <= origin, values[:end], np.nan)
                    reference = SARIMAX(as_of[:, None], order=order, trend=trend).filter(params).forecast(12)
                    np.testing.assert_allclose(forecasts[origin], reference, rtol=1e-8, atol=1e-8)
                np.testing.assert_equal(initial.params, params)
