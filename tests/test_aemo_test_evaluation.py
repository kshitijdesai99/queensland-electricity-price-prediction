"""Automated verification tests for Task 11 independent test evaluation."""

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from aemo_dataset import TEST_STOP, VALIDATION_STOP, prepare_dataset
from aemo_features import AEST, BUFFER, HORIZON, INTERVAL, target_slots
from aemo_supply import FEATURE_SET_C_COLUMNS, SUPPLY_NAMES
from aemo_test_evaluation import (
    build_december_supply_source,
    improvement_over_aemo,
    load_combined_supply_history,
    run_xgboost_test,
    score_daily_mae,
    target_available_by_cutoff,
)


def _epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


def _iso(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


class Task11TestEvaluationTest(unittest.TestCase):
    def test_target_available_by_cutoff_excludes_unready_targets(self):
        cutoff = _epoch("2026-11-30 23:55:00+10:00")
        origin_ok = _epoch("2026-11-30 22:50:00+10:00")
        origin_unready = _epoch("2026-11-30 22:55:00+10:00")
        prices = {}
        for slot in range(origin_ok + INTERVAL, _epoch("2026-12-01 00:00:00+10:00"), INTERVAL):
            # LASTCHANGED is 297 s before settlement -> ready = slot + 3 s
            prices[slot] = (100.0, slot - 297)

        # For origin_ok, last target is 23:50:00 -> ready at 23:50:03 <= 23:55:00
        self.assertTrue(target_available_by_cutoff(prices, target_slots(origin_ok), cutoff))
        # For origin_unready, last target is 23:55:00 -> ready at 23:55:03 > 23:55:00
        self.assertFalse(target_available_by_cutoff(prices, target_slots(origin_unready), cutoff))

        # Missing LASTCHANGED must also fail
        prices_missing = dict(prices)
        prices_missing[origin_ok + INTERVAL] = (100.0, None)
        self.assertFalse(target_available_by_cutoff(prices_missing, target_slots(origin_ok), cutoff))

    def test_improvement_over_aemo_and_daily_mae(self):
        # Origin 23:55 on Nov 30 has first target 00:00 on Dec 1 -> grouped under 2026-12-01
        d1_origin = _epoch("2026-11-30 23:55:00+10:00")
        d2_origin = _epoch("2026-12-02 00:00:00+10:00")
        extra_origin = _epoch("2026-12-02 00:05:00+10:00")
        actuals = {
            d1_origin: (100.0,) * HORIZON,
            d2_origin: (100.0,) * HORIZON,
            extra_origin: (100.0,) * HORIZON,
        }
        forecasts = {
            "AEMO": {d1_origin: (110.0,) * HORIZON, d2_origin: (120.0,) * HORIZON},
            "Chronos-2 C": {
                d1_origin: (105.0,) * HORIZON,
                d2_origin: (110.0,) * HORIZON,
                extra_origin: (100.0,) * HORIZON,  # not in AEMO, must be excluded from common sample
            },
        }
        daily = score_daily_mae(forecasts, actuals)
        self.assertEqual([row["date"] for row in daily], ["2026-12-01", "2026-12-02"])
        self.assertEqual([row["windows"] for row in daily], [1, 1])
        self.assertAlmostEqual(daily[0]["mae"]["AEMO"], 10.0)
        self.assertAlmostEqual(daily[0]["mae"]["Chronos-2 C"], 5.0)
        self.assertAlmostEqual(daily[0]["improvement_vs_aemo_pct"]["Chronos-2 C"], 50.0)
        self.assertAlmostEqual(daily[1]["mae"]["AEMO"], 20.0)
        self.assertAlmostEqual(daily[1]["mae"]["Chronos-2 C"], 10.0)
        self.assertAlmostEqual(daily[1]["improvement_vs_aemo_pct"]["Chronos-2 C"], 50.0)

        scores = {
            "AEMO": {"overall_mae": 15.0, "mae_by_horizon": [15.0] * HORIZON},
            "Chronos-2 C": {"overall_mae": 7.5, "mae_by_horizon": [7.5] * HORIZON},
        }
        improvements = improvement_over_aemo(scores)
        self.assertAlmostEqual(improvements["Chronos-2 C"]["overall_pct"], 50.0)
        self.assertEqual(len(improvements["Chronos-2 C"]["by_horizon_pct"]), HORIZON)
        self.assertAlmostEqual(improvements["AEMO"]["overall_pct"], 0.0)

    def test_december_supply_staging_matches_clean_demand_and_rejects_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "PUBLIC_DISPATCHIS_20261201.zip"
            csv_content = "\n".join([
                'C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,2026/12/01,00:00:08,00000001,,00000001',
                (
                    'I,DISPATCH,REGIONSUM,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,'
                    'INTERVENTION,TOTALDEMAND,AVAILABLEGENERATION,DISPATCHABLEGENERATION,'
                    'SS_SOLAR_CLEAREDMW,SS_WIND_CLEAREDMW,NETINTERCHANGE,LASTCHANGED'
                ),
                # Physical run (INTERVENTION=1) overrides INTERVENTION=0
                'D,DISPATCH,REGIONSUM,5,"2026/12/01 00:05:00",1,QLD1,20261201001,0,6000.0,8000.0,6100.0,0.0,500.0,100.0,"2026/12/01 00:00:03"',
                'D,DISPATCH,REGIONSUM,5,"2026/12/01 00:05:00",1,QLD1,20261201001,1,6050.0,8050.0,6150.0,0.0,510.0,105.0,"2026/12/01 00:00:03"',
                # Exact duplicate of physical run is allowed
                'D,DISPATCH,REGIONSUM,5,"2026/12/01 00:05:00",1,QLD1,20261201001,1,6050.0,8050.0,6150.0,0.0,510.0,105.0,"2026/12/01 00:00:03"',
            ])
            with ZipFile(archive, "w") as zf:
                zf.writestr("PUBLIC_DISPATCHIS_202612010005.CSV", csv_content)

            clean_db = root / "clean.sqlite3"
            with closing(sqlite3.connect(clean_db)) as conn:
                conn.execute("""
                    CREATE TABLE demand (
                        interval_at TEXT PRIMARY KEY, intervention INTEGER,
                        last_changed_at TEXT, report_created_at TEXT, demand_mw REAL
                    )
                """)
                conn.execute(
                    "INSERT INTO demand VALUES (?, ?, ?, ?, ?)",
                    (
                        "2026-12-01 00:05:00+10:00", 1,
                        "2026-12-01 00:00:03+10:00", "2026-12-01 00:00:08+10:00", 6050.0,
                    ),
                )
                conn.commit()

            dest = root / "dec_supply.sqlite3"
            entries = [{"source": "DISPATCHIS_daily", "path": str(archive)}]
            report = build_december_supply_source(dest, cleaned_path=clean_db, entries=entries)
            self.assertEqual(report["matched_clean_demand_rows"], 1)
            self.assertEqual(report["selected_intervention_rows"], 1)
            self.assertEqual(report["exact_duplicate_rows"], 1)

            # Corrupt clean demand and verify mismatch raises ValueError
            with closing(sqlite3.connect(clean_db)) as conn:
                conn.execute("UPDATE demand SET demand_mw = 9999.0")
                conn.commit()
            with self.assertRaises(ValueError):
                build_december_supply_source(dest, cleaned_path=clean_db, entries=entries)

    def test_load_combined_supply_history_merges_pre_and_december(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pre_db = root / "pre.sqlite3"
            dec_db = root / "dec.sqlite3"
            cols = ", ".join(f"{name} REAL" for name in SUPPLY_NAMES)
            for db_path, slot, val in (
                (pre_db, _epoch("2026-11-30 23:55:00+10:00"), 100.0),
                (dec_db, _epoch("2026-12-01 00:00:00+10:00"), 200.0),
            ):
                with closing(sqlite3.connect(db_path)) as conn:
                    conn.execute(
                        f"CREATE TABLE supply (slot INTEGER PRIMARY KEY, intervention INTEGER, "
                        f"changed INTEGER, created INTEGER, demand REAL, {cols})"
                    )
                    conn.execute(
                        f"INSERT INTO supply VALUES (?, 0, ?, ?, 5000.0, {', '.join(['?'] * len(SUPPLY_NAMES))})",
                        (slot, slot - 297, slot - 290, *([val] * len(SUPPLY_NAMES))),
                    )
                    conn.commit()

            combined = load_combined_supply_history(
                "2026-11-30 23:50:00+10:00", "2026-12-01 00:10:00+10:00",
                base_source=pre_db, december_source=dec_db,
            )
            self.assertEqual(len(combined["available_generation"]), 2)
            self.assertEqual(combined["available_generation"][_epoch("2026-11-30 23:55:00+10:00")][0], 100.0)
            self.assertEqual(combined["available_generation"][_epoch("2026-12-01 00:00:00+10:00")][0], 200.0)

    def test_run_xgboost_test_excludes_unavailable_training_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_db = root / "clean.sqlite3"
            dataset_db = root / "test_c.sqlite3"

            # Build 40 training origins ending at 22:55 (whose 60m target 23:55 is ready at 23:55:03 > 23:55:00)
            # plus 3 test origins starting at 23:55
            start_train_origin = _epoch("2026-11-30 19:40:00+10:00")
            end_train_origin = _epoch("2026-11-30 22:55:00+10:00")
            start_test_origin = _epoch("2026-11-30 23:55:00+10:00")
            end_test_origin = _epoch("2026-12-01 00:05:00+10:00")

            prices = {}
            for slot in range(start_train_origin + INTERVAL, end_test_origin + (HORIZON + 1) * INTERVAL, INTERVAL):
                prices[slot] = (80.0 + (slot % 1000) / 100.0, slot - 297)

            with closing(sqlite3.connect(clean_db)) as conn:
                conn.execute(
                    "CREATE TABLE spot_prices (interval_at TEXT PRIMARY KEY, price_aud_mwh REAL, last_changed_at TEXT)"
                )
                conn.executemany(
                    "INSERT INTO spot_prices VALUES (?, ?, ?)",
                    [(_iso(slot), price, _iso(changed)) for slot, (price, changed) in prices.items()],
                )
                conn.commit()

            feature_rows = []
            for origin in list(range(start_train_origin, end_train_origin + 1, INTERVAL)) + list(
                range(start_test_origin, end_test_origin + 1, INTERVAL)
            ):
                row = {
                    name: 1 if kind == "INTEGER" else 50.0 + (origin % 3600) / 100.0
                    for name, kind in FEATURE_SET_C_COLUMNS.items()
                }
                feature_rows.append((origin, row))

            prepare_dataset(
                prices,
                feature_rows,
                FEATURE_SET_C_COLUMNS,
                dataset_db,
                splits=(
                    ("train", "2026-09-02 00:00:00+10:00", VALIDATION_STOP),
                    ("test", VALIDATION_STOP, TEST_STOP),
                ),
            )
            cutoff = "2026-11-30 23:55:00+10:00"
            report, forecasts = run_xgboost_test(
                dataset_path=dataset_db, cleaned_path=clean_db, training_cutoff=cutoff, log=lambda _: None,
            )
            detail = report["XGBoost C"]
            self.assertEqual(detail["excluded_unavailable_target_windows"], 1)
            self.assertEqual(detail["excluded_unavailable_target_origins"], ["2026-11-30 22:55:00+10:00"])
            self.assertLessEqual(_epoch(detail["max_training_target_ready_at"]), _epoch(cutoff))
            self.assertEqual(len(forecasts["XGBoost C"]), 3)


if __name__ == "__main__":
    unittest.main()
