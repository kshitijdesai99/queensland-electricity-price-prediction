import unittest

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from aemo_arimax import fit_arimax, predict_arimax


class SupplyArimaxTest(unittest.TestCase):
    def test_fit_estimates_one_coefficient_for_each_covariate(self):
        generator = np.random.default_rng(192)
        covariates = generator.normal(size=(250, 6))
        prices = covariates @ np.arange(1.0, 7.0) + generator.normal(size=250).cumsum() / 5

        fitted = fit_arimax(prices, covariates)

        np.testing.assert_allclose(fitted.params[:6], np.arange(1.0, 7.0), atol=0.1)

    def test_multivariate_forecasts_match_direct_sarimax_with_delayed_prices(self):
        slots = np.arange(0, 150 * 300, 300)
        prices = 60 + np.sin(slots / 700)
        ready = slots.astype(float)
        ready[119] += 600
        prices[119] = 230.0
        prices[124] = np.nan
        ready[124] = np.inf
        covariates = np.cos(slots[:, None] / np.arange(750, 1350, 100))
        params = [3.0, -2.0, 5.0, -0.5, 2.5, -3.0, 0.35, 0.25, 4.0]
        train = SARIMAX(prices[:110, None], exog=covariates[:110], order=(1, 1, 1)).filter(params)
        origins = slots[119:126]

        forecasts = predict_arimax(train, prices, ready, 0, origins, covariates)

        for origin in origins:
            end = int(origin // 300) + 1
            as_of = np.where(ready[:end] <= origin, prices[:end], np.nan)
            direct = SARIMAX(as_of[:, None], exog=covariates[:end], order=(1, 1, 1)).filter(params)
            np.testing.assert_allclose(
                forecasts[origin], direct.forecast(12, exog=covariates[end:end + 12]),
                rtol=1e-8, atol=1e-8,
            )
