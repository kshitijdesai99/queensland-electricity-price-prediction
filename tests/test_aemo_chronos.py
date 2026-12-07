import unittest

import numpy as np

from aemo_chronos import asof_contexts
from aemo_features import price_grid


class ChronosTest(unittest.TestCase):
    def test_contexts_preserve_timestamp_gaps_and_apply_availability_at_each_origin(self):
        prices = {
            300: (-25.0, 0),
            600: (9_000.0, 600),
            900: (700.0, 1_201),
            1_500: (40.0, 1_200),
            1_800: (75.0, 1_500),
        }
        values, ready = price_grid(prices, 300, 1_800)
        contexts = asof_contexts(values, ready, 300, [600, 900, 1_500], 2)
        np.testing.assert_array_equal(contexts, [
            [-25.0, np.nan],
            [9_000.0, np.nan],
            [np.nan, 40.0],
        ])
