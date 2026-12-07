import unittest

import numpy as np

from aemo_features import HORIZON
from aemo_tabpfn import predict_tabpfn


class TestTabPFN(unittest.TestCase):
    def test_predict_requests_medians_in_ordered_batches(self):
        class Regressor:
            def __init__(self):
                self.batch_sizes = []

            def predict(self, inputs, *, output_type):
                self.batch_sizes.append(len(inputs))
                if output_type != "median":
                    raise AssertionError("Expected median predictions")
                return inputs[:, 0]

        model = Regressor()
        rows = np.arange(HORIZON + 1).reshape(-1, 1)
        actual = predict_tabpfn(model, rows, batch_size=5)
        np.testing.assert_array_equal(actual, rows[:, 0])
        self.assertEqual(model.batch_sizes, [5, 5, 3])
