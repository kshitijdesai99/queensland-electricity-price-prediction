import json
import unittest

import numpy as np

from aemo_features import HORIZON
from aemo_xgboost import BASE_PARAMS, fit_xgboost, predict_xgboost


class XGBoostTest(unittest.TestCase):
    def test_independent_absolute_error_models_keep_horizon_order(self):
        x = np.zeros((8, 2), dtype=np.float32)
        horizon_prices = np.arange(HORIZON) * 100.0 - 400.0
        y = np.tile(horizon_prices, (len(x), 1))

        models = fit_xgboost(x, y, {**BASE_PARAMS, "n_estimators": 2})
        self.assertEqual(len({id(model) for model in models}), HORIZON)
        for model in models:
            config = json.loads(model.save_config())
            self.assertEqual(config["learner"]["objective"]["name"], "reg:absoluteerror")

        forecasts = predict_xgboost(models, (600, 1200), x[:2])
        self.assertEqual(list(forecasts), [600, 1200])
        np.testing.assert_allclose(list(forecasts.values()), y[:2], atol=1e-5)
