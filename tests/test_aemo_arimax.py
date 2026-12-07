import unittest

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from aemo_arimax import demand_covariate, predict_arimax


class ArimaxTest(unittest.TestCase):
    def test_target_covariate_uses_same_causal_lag_at_all_horizons(self):
        demand = {
            -300: (850.0, -600),
            0: (900.0, -300),
            300: (1000.0, 600),
            600: (1100.0, 901),
            900: (1200.0, None),
            1200: (1300.0, 900),
            1500: (1400.0, 1501),
            3600: (9900.0, 3300),
        }

        # The 300-slot demand first becomes eligible at 900. The 600 and 900
        # slots are excluded entirely. The 1500 slot becomes usable at 1801.
        np.testing.assert_equal(
            demand_covariate(demand, 3300, 5700),
            [850.0, 900.0, 900.0, 900.0, 1000.0, 1300.0, 1300.0, 1300.0, 1400.0],
        )

    def test_vector_forecasts_match_direct_sarimax_at_each_historical_origin(self):
        slots = np.arange(0, 150 * 300, 300)
        prices = 60 + np.sin(slots / 700)
        ready = slots.copy().astype(float)
        ready[119] += 600
        prices[119] = 230.0
        prices[124] = np.nan
        ready[124] = np.inf
        covariate = np.cos(slots / 860)[:, None]
        params = [3.0, 0.35, 0.25, 4.0]
        train = SARIMAX(prices[:110, None], exog=covariate[:110], order=(1, 1, 1)).filter(params)
        origins = slots[119:126]

        forecasts = predict_arimax(train, prices, ready, 0, origins, covariate[:, 0])

        for origin in origins:
            end = int(origin // 300) + 1
            as_of = np.where(ready[:end] <= origin, prices[:end], np.nan)
            reference = SARIMAX(as_of[:, None], exog=covariate[:end], order=(1, 1, 1)).filter(params)
            np.testing.assert_allclose(
                forecasts[origin], reference.forecast(12, exog=covariate[end:end + 12]),
                rtol=1e-8, atol=1e-8,
            )
        np.testing.assert_equal(train.params, params)
