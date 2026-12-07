import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import aemo_chronos_demand


class ChronosDemandTest(unittest.TestCase):
    def test_delayed_demand_is_masked_and_batch_origins_are_independent(self):
        # Isolate the Torch integration from XGBoost's OpenMP runtime on macOS.
        if __name__ != "__main__":
            result = subprocess.run(
                [sys.executable, "-m", "tests.test_aemo_chronos_demand"],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return

        import torch
        from chronos import Chronos2Pipeline
        from chronos.chronos2.config import Chronos2CoreConfig
        from chronos.chronos2.model import Chronos2Model

        config = Chronos2CoreConfig(
            d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, reg_token_id=1,
            chronos_config={
                "context_length": 16, "input_patch_size": 16, "input_patch_stride": 16,
                "output_patch_size": 16, "max_output_patches": 1, "use_reg_token": True,
                "quantiles": [step / 10 for step in range(1, 10)],
            },
        )
        pipeline = Chronos2Pipeline(Chronos2Model(config).eval())
        model_inputs = []

        def record_inputs(module, args, kwargs):
            model_inputs.append(kwargs)

        pipeline.model.register_forward_pre_hook(record_inputs, with_kwargs=True)
        forecasts, *_ = aemo_chronos_demand.predict_chronos2(
            pipeline, np.array([40., 45., 50., 55.]), np.array([300, 900, 900, 1_200]),
            300, np.array([600, 900]), 2,
            demand_grid=(np.array([5_000., 5_500., 5_700., 5_800.]), np.array([300, 900, 1_500, 1_500])),
        )

        inputs, = model_inputs
        np.testing.assert_array_equal(inputs["context"].numpy(), [
            [40., np.nan], [5_000., np.nan], [45., 50.], [5_500., np.nan],
        ])
        self.assertEqual(inputs["group_ids"].tolist(), [0, 0, 1, 1])
        self.assertTrue(torch.isnan(inputs["future_covariates"]).all())
        self.assertEqual(list(forecasts), [600, 900])
        self.assertTrue(np.isfinite(list(forecasts.values())).all())
        self.assertEqual(len(forecasts[600]), 12)

        model_inputs.clear()
        forecasts, _, _, price_masked, covariate_masked = (
            aemo_chronos_demand.predict_chronos2_covariates(
                pipeline, np.array([40., 45., 50., 55.]), np.array([300, 900, 900, 1_200]),
                300, np.array([600, 900]), 2,
                covariate_grids={
                    "demand_mw": (np.array([5_000., 5_500., 5_700., 5_800.]), np.array([300, 900, 1_500, 1_500])),
                    "supply_mw": (np.array([1_000., 1_100., np.nan, 1_500.]), np.array([300, 600, np.inf, 1_200])),
                },
                batch_windows=1,
            )
        )
        self.assertEqual(len(model_inputs), 2)
        np.testing.assert_array_equal(model_inputs[0]["context"].numpy(), [
            [40., np.nan], [5_000., np.nan], [1_000., 1_100.],
        ])
        np.testing.assert_array_equal(model_inputs[1]["context"].numpy(), [
            [45., 50.], [5_500., np.nan], [1_100., np.nan],
        ])
        self.assertTrue(all(args["group_ids"].tolist() == [0, 0, 0] for args in model_inputs))
        self.assertTrue(all(torch.isnan(args["future_covariates"]).all() for args in model_inputs))
        self.assertEqual(price_masked, 1)
        self.assertEqual(covariate_masked, {"demand_mw": 2, "supply_mw": 1})
        self.assertEqual(list(forecasts), [600, 900])


if __name__ == "__main__":
    unittest.main()
