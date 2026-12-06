import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from aemo_acquisition import RawDataset
from aemo_cleaning import build_clean


class CleaningTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch("aemo_acquisition.RAW_DIR", self.root))
        self.destination = self.root / "clean.sqlite3"

    def dataset(self, name, header, rows, *, issued=False):
        path = f"{name}{'-issued' if issued else ''}.zip"
        source = f"{name}_daily" if issued else name
        report = ["C,NEMP.WORLD,P5MIN,AEMO,PUBLIC,2026/11/02,00:00:31"] if issued else []
        with ZipFile(self.root / path, "w") as archive:
            archive.writestr("records.csv", "\n".join([*report, header, *rows]))
        return RawDataset(name, ({"path": path, "source": source},), {})

    def fixtures(self, pricing_value="-32.8"):
        price = self.dataset(
            "DISPATCHPRICE", "I,DISPATCH,PRICE,1,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP",
            [
                f"D,DISPATCH,PRICE,1,2026/11/02 00:05:00,1,QLD1,20261101241,0,{pricing_value}",
                "D,DISPATCH,PRICE,1,2026/11/02 00:05:00,1,QLD1,20261101241,1,750",
            ],
        )
        demand = self.dataset(
            "DISPATCHREGIONSUM", "I,DISPATCH,REGIONSUM,1,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND",
            [
                "D,DISPATCH,REGIONSUM,1,2026/11/02 00:05:00,1,QLD1,20261101241,0,7900",
                "D,DISPATCH,REGIONSUM,1,2026/11/02 00:05:00,1,QLD1,20261101241,1,8000",
            ],
        )
        first = "D,P5MIN,REGIONSOLUTION,1,2026/11/02 00:05:00,2026/11/02 00:05:00,QLD1,0,19000"
        forecast = self.dataset(
            "P5MIN_REGIONSOLUTION", "I,P5MIN,REGIONSOLUTION,1,RUN_DATETIME,INTERVAL_DATETIME,REGIONID,INTERVENTION,RRP",
            [
                first,
                first,
                "D,P5MIN,REGIONSOLUTION,1,2026/11/02 00:05:00,2026/11/02 00:05:00,QLD1,1,55",
                "D,P5MIN,REGIONSOLUTION,1,2026/11/02 00:05:00,2026/11/02 00:10:00,QLD1,0,29",
            ],
            issued=True,
        )
        return price, demand, forecast

    def test_clean_joins_use_the_official_price_and_preserve_issue_time(self):
        report = build_clean(self.fixtures(), self.destination)
        with sqlite3.connect(self.destination) as connection:
            self.assertEqual(
                connection.execute("SELECT price_aud_mwh, demand_mw FROM actuals").fetchall(),
                [(-32.8, 8000.0)],
            )
            self.assertEqual(
                connection.execute(
                    "SELECT issue_at, target_at, forecast_aud_mwh, actual_aud_mwh FROM matched_forecasts"
                ).fetchall(),
                [("2026-11-02 00:00:31+10:00", "2026-11-02 00:05:00+10:00", 19000.0, -32.8)],
            )
            self.assertEqual(connection.execute("SELECT count(*) FROM forecasts").fetchone(), (2,))
        self.assertEqual(report["datasets"]["P5MIN_REGIONSOLUTION"]["identical_duplicates"], 1)

    def test_nonfinite_price_does_not_publish_a_database(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            build_clean(self.fixtures("NaN"), self.destination)
        self.assertFalse(self.destination.exists())

    def test_duplicate_with_quoting_and_missing_issue_keeps_the_reported_issue(self):
        price, demand, issued = self.fixtures()
        monthly = self.dataset(
            issued.name, "I,P5MIN,REGIONSOLUTION,1,RUN_DATETIME,INTERVAL_DATETIME,REGIONID,INTERVENTION,RRP",
            ['D,P5MIN,REGIONSOLUTION,1,"2026/11/02 00:05:00","2026/11/02 00:05:00",QLD1,0,19000'],
        )
        forecast = RawDataset(issued.name, monthly.entries + issued.entries, {})
        report = build_clean((price, demand, forecast), self.destination)
        self.assertEqual(report["datasets"][forecast.name]["identical_duplicates"], 2)
        with sqlite3.connect(self.destination) as connection:
            self.assertEqual(
                connection.execute("SELECT issue_at FROM evaluation_pairs").fetchall(),
                [("2026-11-02 00:00:31+10:00",)],
            )

    def test_date_without_interval_time_is_rejected(self):
        price, demand, forecast = self.fixtures()
        price = self.dataset(
            price.name, "I,DISPATCH,PRICE,1,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP",
            ["D,DISPATCH,PRICE,1,2026/11/02,1,QLD1,20261101241,0,100"],
        )
        with self.assertRaisesRegex(ValueError, "timestamp"):
            build_clean((price, demand, forecast), self.destination)

    def test_conflicting_duplicate_is_reported_before_publishing(self):
        price, demand, forecast = self.fixtures()
        price = self.dataset(
            price.name, "I,DISPATCH,PRICE,1,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP",
            [
                "D,DISPATCH,PRICE,1,2026/11/02 00:05:00,1,QLD1,20261101241,0,-32.8",
                "D,DISPATCH,PRICE,1,2026/11/02 00:05:00,1,QLD1,20261101241,0,750",
            ],
        )
        with self.assertRaisesRegex(ValueError, r"conflicting.*00:05:00.*-32\.8.*750"):
            build_clean((price, demand, forecast), self.destination)
        self.assertFalse(self.destination.exists())
