import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from aemo_dataset import open_dataset, prepared_feature_names
from aemo_demand import build_demand_dataset, iter_feature_set_b
from aemo_features import AEST, FEATURES, iter_price_features


class DemandFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.origin = int(datetime(2026, 11, 1, tzinfo=AEST).timestamp())
        self.prices = {
            self.origin + step * 300: (float(step), self.origin + step * 300 - 300)
            for step in range(-300, 15)
        }
        self.demand = {
            self.origin + step * 300: (1000.0 + step, self.origin + step * 300 - 299)
            for step in range(-300, 15)
        }

    def demand_row(self):
        return dict(iter_feature_set_b(self.prices, self.demand, last_origin=self.origin))[self.origin]

    def test_demand_lags_have_their_own_latest_eligible_base_slot(self):
        self.demand[self.origin + 300] = (100_000.0, self.origin - 600)
        row = self.demand_row()
        price_row = list(iter_price_features(self.prices, last_origin=self.origin))[-1][2]
        self.assertEqual({name: row[name] for name in FEATURES}, {name: price_row[name] for name in FEATURES})
        self.assertEqual({name: value for name, value in row.items() if name.startswith("demand_")}, {
            "demand_current": 999.0,
            "demand_lag_5m": 998.0,
            "demand_lag_30m": 993.0,
            "demand_lag_60m": 987.0,
            "demand_lag_24h": 711.0,
            "demand_mean_60m": 993.5,
        })

    def test_exact_buffer_boundary_permits_current_demand(self):
        self.demand[self.origin] = (1234.0, self.origin - 300)
        self.assertEqual(self.demand_row()["demand_current"], 1234.0)

    def test_missing_and_late_demand_are_excluded_from_exact_slots(self):
        del self.demand[self.origin - 5 * 300]
        late = self.origin - 289 * 300
        self.demand[late] = (1234.0, late + 301)
        row = self.demand_row()
        self.assertEqual(row["demand_current"], 999.0)
        self.assertEqual(row["demand_lag_30m"], 993.0)
        self.assertIsNone(row["demand_lag_24h"])
        self.assertIsNone(row["demand_mean_60m"])

    def test_builder_excludes_december_and_keeps_standard_x_y_alignment(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        destination = directory / "feature_set_b.sqlite3"
        cleaned_path = directory / "aemo.sqlite3"
        november = datetime.fromtimestamp(self.origin, AEST)
        december = (november + timedelta(days=30)).isoformat(sep=" ")

        def timestamp(epoch):
            return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")

        with closing(sqlite3.connect(cleaned_path)) as connection:
            connection.executescript("""
                CREATE TABLE spot_prices (interval_at TEXT, price_aud_mwh REAL, last_changed_at TEXT);
                CREATE TABLE demand (
                    interval_at TEXT, demand_mw REAL, last_changed_at TEXT, report_created_at TEXT
                );
            """)
            connection.executemany("INSERT INTO spot_prices VALUES (?, ?, ?)", (
                (timestamp(slot), value, timestamp(changed))
                for slot, (value, changed) in self.prices.items()
            ))
            connection.executemany("INSERT INTO demand VALUES (?, ?, ?, ?)", (
                (timestamp(slot), value, timestamp(changed), timestamp(changed + 5))
                for slot, (value, changed) in self.demand.items()
            ))
            connection.execute("INSERT INTO spot_prices VALUES (?, 999999.0, ?)", (december, december))
            connection.execute("INSERT INTO demand VALUES (?, 999999.0, ?, ?)", (december, december, december))
            connection.commit()

        report = build_demand_dataset(destination, cleaned_path=cleaned_path, availability_root=directory)
        self.assertEqual(report["validation"]["x_shape"], [4, 16])
        self.assertEqual(report["validation"]["y_shape"], [4, 12])
        self.assertEqual(report["demand_timing"]["source_slots"], 315)
        self.assertEqual(report["demand_timing"]["archive_report_creation"]["rows"], 315)
        self.assertEqual(report["demand_timing"]["archive_report_creation"]["seconds_after_lastchanged"], {
            "min": 5, "median": 5, "max": 5,
        })
        with closing(open_dataset(destination)) as connection:
            (stored_report,) = connection.execute("SELECT report FROM dataset_report").fetchone()
            self.assertEqual(json.loads(stored_report), report)
            self.assertEqual(prepared_feature_names(connection)[:10], FEATURES)
            self.assertEqual(
                connection.execute("SELECT split, prediction_at FROM X").fetchall(),
                connection.execute("SELECT split, prediction_at FROM Y").fetchall(),
            )
            self.assertEqual(connection.execute("SELECT MAX(target_end) FROM Y").fetchone(), (
                timestamp(self.origin + 14 * 300),
            ))


if __name__ == "__main__":
    unittest.main()
