import csv
import io
import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from aemo_features import AEST


class SupplySourceTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.archive = self.folder / "PUBLIC_DISPATCHIS_20261130.zip"
        self.destination = self.folder / "supply.sqlite3"
        self.cleaned = self.folder / "demand.sqlite3"
        self.issue = "2026/11/30 23:51:10"
        self.base_fields = ["SETTLEMENTDATE", "RUNNO", "REGIONID", "DISPATCHINTERVAL", "INTERVENTION",
                            "TOTALDEMAND", "LASTCHANGED", "AVAILABLEGENERATION", "DISPATCHABLEGENERATION",
                            "SS_SOLAR_CLEAREDMW", "SS_WIND_CLEAREDMW", "NETINTERCHANGE"]
        self.pricing = ["2026/11/30 23:55:00", 1, "QLD1", 20261130287, 0, 5000,
                        "2026/11/30 23:50:03", "6150", "5100", "0", "550", "123"]
        self.physical = ["2026/11/30 23:55:00", 1, "QLD1", 20261130287, 1, 5100,
                         "2026/11/30 23:50:04", "6175.12", "5200", "0", "541", "-127.5"]
        self.december = ["2026/12/01 00:00:00", 1, "QLD1", 20261130288, 0, "unused",
                         "", "", "", "", "", ""]
        with closing(sqlite3.connect(self.cleaned)) as db:
            db.execute("""
                CREATE TABLE demand (interval_at TEXT, demand_mw REAL, intervention INTEGER,
                                     last_changed_at TEXT, report_created_at TEXT)
            """)
            db.execute("INSERT INTO demand VALUES (?, ?, ?, ?, ?)", (
                "2026-11-30 23:55:00+10:00", 5100.0, 1,
                "2026-11-30 23:50:04+10:00", "2026-11-30 23:51:10+10:00",
            ))
            db.commit()

    def write_archive(self, *rows):
        csv_file = io.StringIO(newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["C", "NEMP.WORLD", "DISPATCHIS", "AEMO", "", *self.issue.split()])
        writer.writerow(["I", "DISPATCH", "REGIONSUM", "10", *self.base_fields])
        writer.writerows(["D", "DISPATCH", "REGIONSUM", "10", *row] for row in rows)
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("report.csv", csv_file.getvalue())
        return {"source": "DISPATCHIS_daily", "path": str(self.archive)}

    def test_source_uses_physical_run_and_excludes_december_month_boundary(self):
        from aemo_supply import build_supply_source, load_supply_history

        entries = [self.write_archive(self.pricing, self.physical, self.physical, self.december)]
        report = build_supply_source(self.destination, cleaned_path=self.cleaned, entries=entries)
        history = load_supply_history("2026-11-30 00:00:00+10:00", "2026-12-01 00:00:00+10:00",
                                      source_path=self.destination)
        slot = int(datetime(2026, 11, 30, 23, 55, tzinfo=AEST).timestamp())
        self.assertEqual(history, {
            "available_generation": {slot: (6175.12, slot - 296)},
            "dispatchable_generation": {slot: (5200.0, slot - 296)},
            "scheduled_solar": {slot: (0.0, slot - 296)},
            "scheduled_wind": {slot: (541.0, slot - 296)},
            "net_interchange": {slot: (-127.5, slot - 296)},
        })
        self.assertEqual(report["selected_intervention_rows"], 1)
        self.assertEqual(report["exact_duplicate_rows"], 1)
        self.assertEqual(report["out_of_range_rows"], 1)
        self.assertEqual(report["matched_clean_demand_rows"], 1)

    def test_source_rejects_conflicting_duplicate_run(self):
        from aemo_supply import build_supply_source

        conflicting = [*self.physical[:-1], "-999"]
        entries = [self.write_archive(self.physical, conflicting)]
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            build_supply_source(self.destination, cleaned_path=self.cleaned, entries=entries)
        self.assertFalse(self.destination.exists())


class SupplyFeaturesTest(unittest.TestCase):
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

    def test_features_keep_b_unchanged_and_use_independent_as_of_grids(self):
        from aemo_demand import iter_feature_set_b
        from aemo_supply import FEATURE_SET_C_COLUMNS, SUPPLY_NAMES, iter_feature_set_c

        supply = {name: {slot: (value + 100, changed) for slot, (value, changed) in self.prices.items()}
                  for name in SUPPLY_NAMES}
        solar = supply["scheduled_solar"]
        solar[self.origin + 300] = (100_000.0, self.origin - 600)
        solar[self.origin] = (10_000.0, self.origin - 299)
        solar[self.origin - 7 * 300] = (1_000.0, self.origin - 7 * 300 + 301)
        wind = supply["scheduled_wind"]
        del wind[self.origin - 5 * 300]
        supply["net_interchange"][self.origin] = (-25.0, self.origin - 300)

        b_row = dict(iter_feature_set_b(self.prices, self.demand, last_origin=self.origin))[self.origin]
        row = dict(iter_feature_set_c(self.prices, self.demand, supply, last_origin=self.origin))[self.origin]
        self.assertEqual(len(FEATURE_SET_C_COLUMNS), 31)
        self.assertEqual({name: row[name] for name in b_row}, b_row)
        self.assertEqual({
            name: row[name] for name in row if name.startswith(("scheduled_solar_", "scheduled_wind_"))
        }, {
            "scheduled_solar_current": 99.0,
            "scheduled_solar_lag_30m": None,
            "scheduled_solar_mean_60m": None,
            "scheduled_wind_current": 100.0,
            "scheduled_wind_lag_30m": 94.0,
            "scheduled_wind_mean_60m": None,
        })
        self.assertEqual(row["net_interchange_current"], -25.0)
        self.assertEqual(row["available_generation_mean_60m"], 94.5)

    def test_pending_previous_interval_can_become_eligible(self):
        from aemo_supply import iter_feature_set_c

        supply = {"available_generation": {
            self.origin - 600: (7.0, self.origin - 900),
            self.origin: (9.0, self.origin + 300),
        }}
        rows = dict(iter_feature_set_c(self.prices, self.demand, supply, last_origin=self.origin + 600))
        self.assertEqual(rows[self.origin]["available_generation_current"], 7.0)
        self.assertEqual(rows[self.origin + 300]["available_generation_current"], 7.0)
        self.assertEqual(rows[self.origin + 600]["available_generation_current"], 9.0)

    def test_builder_reports_supply_only_exclusions_and_keeps_standard_xy_alignment(self):
        from aemo_dataset import open_dataset, prepared_feature_names
        from aemo_supply import FEATURE_SET_C_COLUMNS, SUPPLY_NAMES, build_supply_dataset

        folder = Path(self.enterContext(TemporaryDirectory()))
        source, cleaned, destination = (folder / f"{name}.sqlite3" for name in ("source", "cleaned", "prepared"))
        def fmt(slot):
            return datetime.fromtimestamp(slot, AEST).isoformat(sep=" ")

        with closing(sqlite3.connect(cleaned)) as db:
            db.executescript("""
                CREATE TABLE spot_prices (interval_at TEXT, price_aud_mwh REAL, last_changed_at TEXT);
                CREATE TABLE demand (interval_at TEXT, demand_mw REAL, last_changed_at TEXT);
            """)
            db.executemany("INSERT INTO spot_prices VALUES (?, ?, ?)",
                           ((fmt(slot), value, fmt(changed)) for slot, (value, changed) in self.prices.items()))
            db.executemany("INSERT INTO demand VALUES (?, ?, ?)",
                           ((fmt(slot), value, fmt(changed)) for slot, (value, changed) in self.demand.items()))
            december = "2026-12-01 00:00:00+10:00"
            db.execute("INSERT INTO spot_prices VALUES (?, 999999.0, ?)", (december, december))
            db.commit()
        with closing(sqlite3.connect(source)) as db:
            db.execute(f"CREATE TABLE supply (slot INTEGER, changed INTEGER, created INTEGER, {', '.join(SUPPLY_NAMES)})")
            db.execute("CREATE TABLE source_report (report TEXT)")
            db.execute("INSERT INTO source_report VALUES ('{}')")
            db.executemany("INSERT INTO supply VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                (slot, changed, changed + 5, 6100.0, 5600.0,
                 None if slot == self.origin - 11 * 300 else 5.0, 57.0, -200.0)
                for slot, (_, changed) in self.prices.items()
            ))
            db.commit()

        report = build_supply_dataset(destination, cleaned_path=cleaned, source_path=source)
        self.assertEqual(report["validation"]["x_shape"], [2, 31])
        self.assertEqual(report["validation"]["y_shape"], [2, 12])
        self.assertEqual(report["validation"]["supply_only_input_skips"], 2)
        self.assertEqual(report["validation"]["missing_by_supply_feature"]["scheduled_solar_mean_60m"], 2)
        self.assertEqual(report["supply_coverage"]["fields"]["scheduled_solar"]["missing_values_on_source_slots"], 1)
        with closing(open_dataset(destination)) as db:
            self.assertEqual(json.loads(db.execute("SELECT report FROM dataset_report").fetchone()[0]), report)
            self.assertEqual(prepared_feature_names(db), tuple(FEATURE_SET_C_COLUMNS))
            self.assertEqual(db.execute("SELECT prediction_at FROM X WHERE split = 'validation'").fetchall(),
                             db.execute("SELECT prediction_at FROM Y WHERE split = 'validation'").fetchall())
            self.assertEqual(db.execute("SELECT max(target_end) FROM Y").fetchone(), (fmt(self.origin + 14 * 300),))


if __name__ == "__main__":
    unittest.main()
