import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aemo_dataset import TARGETS, build_dataset, open_dataset
from aemo_features import FEATURES


class PreparedDatasetTest(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.directory) / "dataset.sqlite3"
        self.aest = timezone(timedelta(hours=10))
        self.origin = int(datetime(2026, 11, 1, tzinfo=self.aest).timestamp())
        self.prices = {
            self.origin + step * 300: (float(step), self.origin + step * 300 - 297)
            for step in range(-288, 37)
        }
        self.splits = tuple(
            (name, self.timestamp(first), self.timestamp(first + 12))
            for name, first in (("train", 1), ("validation", 13), ("test", 25))
        )

    def timestamp(self, step):
        return datetime.fromtimestamp(self.origin + step * 300, self.aest).isoformat(sep=" ")

    def test_all_labels_stay_in_their_split_and_x_y_share_keys(self):
        last_target = self.origin + 36 * 300
        self.prices[last_target] = (-1200, last_target + 301)
        summary = build_dataset(self.prices, self.path, splits=self.splits)
        with closing(open_dataset(self.path)) as connection:
            self.assertEqual(
                connection.execute("SELECT split, prediction_at FROM X").fetchall(),
                connection.execute("SELECT split, prediction_at FROM Y").fetchall(),
            )
            self.assertEqual(
                connection.execute("""
                    SELECT split, prediction_at, target_start, target_end, y_05m, y_60m
                    FROM Y ORDER BY prediction_at
                """).fetchall(),
                [
                    ("train", self.timestamp(0), self.timestamp(1), self.timestamp(12), 1.0, 12.0),
                    ("validation", self.timestamp(12), self.timestamp(13), self.timestamp(24), 13.0, 24.0),
                    ("test", self.timestamp(24), self.timestamp(25), self.timestamp(36), 25.0, -1200.0),
                ],
            )
            self.assertEqual(
                connection.execute("SELECT price_current FROM X ORDER BY prediction_at").fetchall(),
                [(-1.0,), (11.0,), (23.0,)],
            )
        self.assertEqual(summary["test"]["x_shape"], [1, len(FEATURES)])
        self.assertEqual(summary["test"]["y_shape"], [1, len(TARGETS)])

    def test_unavailable_validation_input_has_an_exact_timestamp(self):
        slot = self.origin + 11 * 300
        self.prices[slot] = (99.0, slot + 301)
        summary = build_dataset(self.prices, self.path, splits=self.splits)
        self.assertEqual(summary["train"]["x_shape"], [1, 10])
        self.assertEqual(summary["validation"]["x_shape"], [0, 10])
        self.assertEqual(summary["validation"]["input_skips"], 1)
        with closing(open_dataset(self.path)) as connection:
            actual = connection.execute("""
                SELECT prediction_at, missing_features FROM unavailable_inputs
                WHERE split = 'validation' AND complete_target_window = 1
            """).fetchone()
        self.assertEqual(actual[0], self.timestamp(12))
        self.assertIn("price_lag_5m", actual[1])

    def test_incomplete_test_tail_cannot_enter_y(self):
        del self.prices[self.origin + 36 * 300]
        summary = build_dataset(self.prices, self.path, splits=self.splits)
        self.assertEqual(summary["test"]["y_shape"], [0, 12])
        with closing(open_dataset(self.path)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM Y WHERE split = 'test'").fetchone(), (0,))
