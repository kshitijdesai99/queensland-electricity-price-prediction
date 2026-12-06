"""Validate the Queensland AEMO snapshot and build SQLite tables for analysis."""

import csv
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from aemo_acquisition import RAW_DIR, load_raw, raw_rows


CLEAN_DB = RAW_DIR.parent.parent / "clean" / "aemo.sqlite3"
AEST = ZoneInfo("Australia/Brisbane")
SOURCES = {
    "DISPATCHPRICE": ("source_prices", "spot_prices", "RRP"),
    "DISPATCHREGIONSUM": ("source_demand", "demand", "TOTALDEMAND"),
    "P5MIN_REGIONSOLUTION": ("source_forecasts", "forecasts", "RRP"),
}


@lru_cache(maxsize=16_384)
def market_time(value, *, interval=False):
    if len(value) != 19 or value[10] != " ":
        raise ValueError(f"expected a whole-second AEST timestamp, got {value!r}")
    parsed = datetime.fromisoformat(value.replace("/", "-"))
    if parsed.tzinfo is not None or parsed.microsecond:
        raise ValueError(f"expected a whole-second AEST timestamp, got {value!r}")
    if interval and (parsed.second or parsed.minute % 5):
        raise ValueError(f"not a five-minute interval boundary: {value!r}")
    local = parsed.replace(tzinfo=AEST)
    return local, local.isoformat(sep=" ")


def typed_rows(dataset, value_column, forecast):
    for entry in dataset.entries:
        prior_columns = None
        for _, columns, target, run, issue, line in raw_rows(entry, (dataset.name,)):
            if prior_columns is not columns:
                index = {name: position for position, name in enumerate(columns, 4)}
                prior_columns = columns
            fields = next(csv.reader([line.decode()]))
            try:
                if len(fields) != len(columns) + 4:
                    raise ValueError("record width differs from the source header")
                target_at, target_text = market_time(target.decode(), interval=True)
                issue_at, issued = market_time(issue) if issue else (None, None)
                changed = fields[index["LASTCHANGED"]] if "LASTCHANGED" in index else ""
                changed_at = market_time(changed)[1] if changed else None
                intervention = int(fields[index["INTERVENTION"]])
                if intervention not in (0, 1):
                    raise ValueError("INTERVENTION must be 0 or 1")
                value = float(fields[index[value_column]])
                if not math.isfinite(value):
                    raise ValueError(f"{value_column} must be finite")
                if forecast:
                    run_at, run_text = market_time(run.decode(), interval=True)
                    if not timedelta(0) <= target_at - run_at <= timedelta(minutes=55):
                        raise ValueError("forecast target is outside the 12 five-minute intervals")
                    if issue_at is not None and issue_at > run_at:
                        raise ValueError("forecast report was created after its first target")
                    key = (run_text, target_text, intervention)
                else:
                    key = (
                        target_text,
                        intervention,
                        int(fields[index["RUNNO"]]),
                        int(fields[index["DISPATCHINTERVAL"]]),
                    )
            except (IndexError, KeyError, ValueError) as error:
                raise ValueError(f"{dataset.name} in {entry['path']} at {target!r}: {error}") from error
            signature = blake2b("\0".join(fields[1:]).encode(), digest_size=16).digest()
            yield (*key, value, issued, changed_at, signature)


def insert_source(connection, dataset):
    source, _, value_column = SOURCES[dataset.name]
    forecast = dataset.name == "P5MIN_REGIONSOLUTION"
    if forecast:
        key = "run_at TEXT, target_at TEXT, intervention INTEGER"
        pk = "run_at, target_at, intervention"
        placeholders = "?, ?, ?, ?, ?, ?, ?"
    else:
        key = "interval_at TEXT, intervention INTEGER, run_number INTEGER, dispatch_interval INTEGER"
        pk = "interval_at, intervention, run_number, dispatch_interval"
        placeholders = "?, ?, ?, ?, ?, ?, ?, ?"
    connection.execute(f"""
        CREATE TABLE {source} (
            {key}, value REAL NOT NULL, reported_at TEXT, last_changed_at TEXT,
            signature BLOB NOT NULL, identical INTEGER NOT NULL DEFAULT 0,
            conflicting INTEGER NOT NULL DEFAULT 0, conflicting_value REAL,
            conflicting_reported_at TEXT,
            PRIMARY KEY ({pk})
        ) STRICT, WITHOUT ROWID
    """)
    same = f"""(
        {source}.signature = excluded.signature
        AND (
            {source}.reported_at IS NULL OR excluded.reported_at IS NULL
            OR {source}.reported_at = excluded.reported_at
        )
    )"""
    connection.executemany(f"""
        INSERT INTO {source} ({pk}, value, reported_at, last_changed_at, signature)
        VALUES ({placeholders})
        ON CONFLICT DO UPDATE SET
            identical = identical + {same},
            conflicting = conflicting + NOT {same},
            conflicting_value = CASE WHEN NOT {same} THEN excluded.value ELSE conflicting_value END,
            conflicting_reported_at = CASE
                WHEN NOT {same} THEN excluded.reported_at ELSE conflicting_reported_at
            END,
            reported_at = CASE
                WHEN {same} THEN coalesce({source}.reported_at, excluded.reported_at)
                ELSE {source}.reported_at
            END
    """, typed_rows(dataset, value_column, forecast))
    unique, identical, conflicts = connection.execute(f"""
        SELECT count(*), coalesce(sum(identical), 0), coalesce(sum(conflicting), 0) FROM {source}
    """).fetchone()
    if conflicts:
        examples = connection.execute(f"""
            SELECT {pk}, value, conflicting_value, reported_at, conflicting_reported_at
            FROM {source} WHERE conflicting > 0 LIMIT 5
        """).fetchall()
        raise ValueError(
            f"{dataset.name} has {conflicts} conflicting duplicate records. The source fields "
            f"or known report times differ. Examples (key, values, report times): {examples}"
        )
    return {
        "before": unique + identical,
        "identical_duplicates": identical,
        "conflicting_duplicates": conflicts,
    }


VIEWS = """
CREATE VIEW spot_prices AS
SELECT 'QLD1' AS region_id, interval_at, value AS price_aud_mwh, intervention,
       reported_at AS report_created_at, last_changed_at
FROM source_prices WHERE intervention = 0;

CREATE VIEW demand AS
SELECT 'QLD1' AS region_id, d.interval_at, value AS demand_mw, intervention,
       reported_at AS report_created_at, last_changed_at
FROM source_demand d
WHERE d.intervention = 1 OR NOT EXISTS (
    SELECT 1 FROM source_demand p WHERE p.interval_at = d.interval_at AND p.intervention = 1
);

CREATE VIEW forecasts AS
SELECT 'QLD1' AS region_id, run_at, target_at, value AS forecast_aud_mwh,
       reported_at AS issue_at, last_changed_at
FROM source_forecasts WHERE intervention = 0;

CREATE VIEW actuals AS
SELECT p.region_id, p.interval_at, p.price_aud_mwh, d.demand_mw
FROM spot_prices p JOIN demand d USING (region_id, interval_at);

CREATE VIEW matched_forecasts AS
SELECT f.*, p.price_aud_mwh AS actual_aud_mwh
FROM forecasts f JOIN spot_prices p ON f.region_id = p.region_id AND f.target_at = p.interval_at;

CREATE VIEW evaluation_pairs AS
SELECT * FROM matched_forecasts WHERE issue_at IS NOT NULL;
"""


def validate_joins(connection, datasets):
    for dataset, (_, view, _) in SOURCES.items():
        clean_count = connection.execute(f"SELECT count(*) FROM {view}").fetchone()[0]
        counts = datasets[dataset]
        counts["after"] = clean_count
        counts["alternate_runs_omitted"] = counts["before"] - counts["identical_duplicates"] - clean_count

    for view in ("spot_prices", "demand"):
        duplicate = connection.execute(f"""
            SELECT interval_at FROM {view} GROUP BY interval_at HAVING count(*) > 1 LIMIT 1
        """).fetchone()
        if duplicate:
            raise ValueError(f"multiple {view} rows for interval {duplicate[0]}")
    duplicate_issue = connection.execute("""
        SELECT issue_at, target_at FROM forecasts WHERE issue_at IS NOT NULL
        GROUP BY issue_at, target_at HAVING count(*) > 1 LIMIT 1
    """).fetchone()
    if duplicate_issue:
        raise ValueError(f"multiple forecasts for issue and target {duplicate_issue}")

    actuals = connection.execute("SELECT count(*) FROM actuals").fetchone()[0]
    matched, exact_issue = connection.execute("""
        SELECT count(*), count(issue_at) FROM matched_forecasts
    """).fetchone()
    all_issued = connection.execute("SELECT count(issue_at) FROM forecasts").fetchone()[0]
    forecast_count = datasets["P5MIN_REGIONSOLUTION"]["after"]
    return {
        "actuals_matched": actuals,
        "prices_without_demand": datasets["DISPATCHPRICE"]["after"] - actuals,
        "demand_without_prices": datasets["DISPATCHREGIONSUM"]["after"] - actuals,
        "forecasts_matched": matched,
        "forecasts_without_actual": forecast_count - matched,
        "forecasts_missing_issue": forecast_count - all_issued,
        "forecasts_matched_with_issue": exact_issue,
    }


def build_clean(datasets=None, destination=CLEAN_DB):
    """Build and validate a snapshot before replacing the cleaned database."""
    if datasets is None:
        datasets = load_raw()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        temporary = Path(folder) / destination.name
        with closing(sqlite3.connect(temporary)) as connection:
            # The temporary database can be discarded if loading is interrupted.
            connection.execute("PRAGMA journal_mode = OFF")
            counts = {}
            for dataset in datasets:
                counts[dataset.name] = insert_source(connection, dataset)
                connection.commit()
                print(f"Validated {counts[dataset.name]['before']:,} {dataset.name} rows", flush=True)
            connection.executescript(VIEWS)
            joins = validate_joins(connection, counts)
            report = {"datasets": counts, "joins": joins}
            connection.execute("CREATE TABLE cleaning_report (report TEXT NOT NULL)")
            connection.execute("INSERT INTO cleaning_report VALUES (?)", (json.dumps(report),))
            connection.commit()
        temporary.replace(destination)
    return report


def open_cleaned(path=CLEAN_DB):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


if __name__ == "__main__":
    print(json.dumps(build_clean(), indent=2))
