"""Stage observed Queensland dispatch supply rows and build Feature Set C."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from hashlib import blake2b
from itertools import batched, zip_longest
from math import fsum, isfinite
from pathlib import Path
from re import search
from tempfile import TemporaryDirectory

from aemo_acquisition import MANIFEST, raw_rows
from aemo_cleaning import CLEAN_DB, market_time, open_cleaned
from aemo_dataset import DATASET_DB, VALIDATION_STOP, prepare_dataset
from aemo_demand import (
    DEMAND_SPLITS,
    FEATURE_SET_B_COLUMNS,
    _seconds_summary,
    iter_feature_set_b,
    load_demand_history,
)
from aemo_features import (
    AEST,
    BUFFER,
    HORIZON,
    HOUR,
    INTERVAL,
    LATE_UPDATE_LIMIT,
    TRAINING_START,
    load_price_history,
)


SUPPLY_DATASET_DB = DATASET_DB.with_name("feature_set_c.sqlite3")
SUPPLY_SOURCE_DB = CLEAN_DB.with_name("dispatch_supply_qld1.sqlite3")
SUPPLY_FIELDS = {
    "available_generation": "AVAILABLEGENERATION",
    "dispatchable_generation": "DISPATCHABLEGENERATION",
    "scheduled_solar": "SS_SOLAR_CLEAREDMW",
    "scheduled_wind": "SS_WIND_CLEAREDMW",
    "net_interchange": "NETINTERCHANGE",
}
SUPPLY_NAMES = tuple(SUPPLY_FIELDS)
SUPPLY_FEATURES = tuple(
    f"{name}_{suffix}" for name in SUPPLY_NAMES for suffix in ("current", "lag_30m", "mean_60m")
)
FEATURE_SET_C_COLUMNS = FEATURE_SET_B_COLUMNS | dict.fromkeys(SUPPLY_FEATURES, "REAL")
_DISPATCH_TABLE = "DISPATCHREGIONSUM"
_NOVEMBER_DAILY_SOURCE = "DISPATCHIS_daily"
_VALUES_SQL = ", ".join(SUPPLY_NAMES)


def _archive_entries(manifest_path):
    entries = []
    months = set()
    days = set()
    for entry in json.loads(manifest_path.read_text()):
        filename = Path(entry["path"]).name
        if entry["source"] == _DISPATCH_TABLE:
            match = search(r"(\d{6})010000\.zip$", filename)
            if match is not None and "202110" <= match[1] <= "202610":
                months.add(match[1])
                entries.append(entry)
        elif entry["source"] == _NOVEMBER_DAILY_SOURCE:
            match = search(r"^PUBLIC_DISPATCHIS_(202611\d{2})\.zip$", filename)
            if match is not None and "20261101" <= match[1] <= "20261130":
                days.add(match[1])
                entries.append(entry)

    expected_months = {
        f"{year}{month:02}" for year in range(2021, 2027) for month in range(1, 13)
        if 202110 <= year * 100 + month <= 202610
    }
    expected_days = {f"202611{day:02}" for day in range(1, 31)}
    if missing := sorted((expected_months - months) | (expected_days - days)):
        raise ValueError(f"Missing DISPATCHREGIONSUM archives for: {', '.join(missing)}")
    return entries


def _epoch(iso_timestamp):
    parsed = datetime.fromisoformat(iso_timestamp)
    if parsed.tzinfo is None:
        raise ValueError("Expected a timezone-aware ISO timestamp")
    return int(parsed.timestamp())


def _archive_epoch(timestamp, *, interval=False):
    return int(market_time(timestamp, interval=interval)[0].timestamp()) if timestamp else None


def _supply_rows(entries, counts):
    start = datetime.fromisoformat(TRAINING_START).strftime("%Y/%m/%d %H:%M:%S").encode()
    stop = datetime.fromisoformat(VALIDATION_STOP).strftime("%Y/%m/%d %H:%M:%S").encode()
    for entry in entries:
        counts[entry["source"]] += 1
        previous_columns = None
        for _, columns, target, _, created, line in raw_rows(entry, (_DISPATCH_TABLE,)):
            if not start <= target < stop:
                counts["out_of_range_rows"] += 1
                continue
            if previous_columns is not columns:
                index = {name: position for position, name in enumerate(columns, 4)}
                indices = [index.get(field) for field in SUPPLY_FIELDS.values()]
                previous_columns = columns
            fields = next(csv.reader([line.decode()]))
            try:
                if len(fields) != len(columns) + 4:
                    raise ValueError("record width differs from the source header")
                intervention = int(fields[index["INTERVENTION"]])
                if intervention not in (0, 1):
                    raise ValueError("INTERVENTION must be 0 or 1")
                demand = float(fields[index["TOTALDEMAND"]])
                values = tuple(float(fields[i]) if i is not None and fields[i] else None for i in indices)
                if not isfinite(demand) or any(value is not None and not isfinite(value) for value in values):
                    raise ValueError("demand and supplied dispatch quantities must be finite")
                key = (
                    _archive_epoch(target.decode(), interval=True),
                    intervention,
                    int(fields[index["RUNNO"]]),
                    int(fields[index["DISPATCHINTERVAL"]]),
                )
                # Match the existing cleaner's full-record equality, excluding the CSV record marker.
                signature = blake2b("\0".join(fields[1:]).encode(), digest_size=16).digest()
                changed = _archive_epoch(fields[index["LASTCHANGED"]]) if "LASTCHANGED" in index else None
                issue = _archive_epoch(created)
            except (IndexError, KeyError, ValueError) as error:
                raise ValueError(f"{_DISPATCH_TABLE} in {entry['path']} at {target!r}: {error}") from error
            counts["source_rows"] += 1
            yield (*key, changed, issue, demand, *values, signature)


def _select_physical_supply(connection, entries, counts):
    value_columns = ", ".join(f"{name} REAL" for name in SUPPLY_NAMES)
    connection.executescript(f"""
        CREATE TEMP TABLE candidate (
            slot INTEGER, intervention INTEGER, run_number INTEGER, dispatch_interval INTEGER,
            changed INTEGER, created INTEGER, demand REAL NOT NULL, {value_columns},
            signature BLOB NOT NULL, duplicates INTEGER NOT NULL DEFAULT 0,
            conflicts INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (slot, intervention, run_number, dispatch_interval)
        ) STRICT, WITHOUT ROWID;
        CREATE TABLE supply (
            slot INTEGER PRIMARY KEY, intervention INTEGER NOT NULL,
            changed INTEGER, created INTEGER, demand REAL NOT NULL, {value_columns}
        ) STRICT;
        CREATE TABLE source_report (report TEXT NOT NULL);
    """)
    same = """(
        candidate.signature = excluded.signature
        AND (candidate.created IS NULL OR excluded.created IS NULL OR candidate.created = excluded.created)
    )"""
    connection.executemany(f"""
        INSERT INTO candidate (
            slot, intervention, run_number, dispatch_interval, changed, created, demand, {_VALUES_SQL}, signature
        ) VALUES ({", ".join(["?"] * (8 + len(SUPPLY_NAMES)))})
        ON CONFLICT DO UPDATE SET
            duplicates = duplicates + {same},
            conflicts = conflicts + NOT {same},
            created = CASE WHEN {same} THEN coalesce(candidate.created, excluded.created) ELSE candidate.created END
    """, _supply_rows(entries, counts))
    conflict = connection.execute("""
        SELECT slot, intervention, run_number, dispatch_interval FROM candidate WHERE conflicts > 0 LIMIT 1
    """).fetchone()
    if conflict is not None:
        raise ValueError(f"DISPATCHREGIONSUM has a conflicting duplicate run {conflict}")

    duplicate = connection.execute("""
        SELECT c.slot FROM candidate c
        WHERE c.intervention = (
            SELECT max(p.intervention) FROM candidate p WHERE p.slot = c.slot
        )
        GROUP BY c.slot HAVING count(*) > 1 LIMIT 1
    """).fetchone()
    if duplicate is not None:
        raise ValueError(f"DISPATCHREGIONSUM has multiple physical dispatch runs at slot {duplicate[0]}")

    connection.execute(f"""
        INSERT INTO supply
        SELECT c.slot, c.intervention, c.changed, c.created, c.demand, {_VALUES_SQL}
        FROM candidate c
        WHERE c.intervention = (
            SELECT max(p.intervention) FROM candidate p WHERE p.slot = c.slot
        )
    """)
    counts["exact_duplicate_rows"], = connection.execute(
        "SELECT coalesce(sum(duplicates), 0) FROM candidate"
    ).fetchone()
    counts["selected_intervention_rows"], = connection.execute(
        "SELECT count(*) FROM supply WHERE intervention = 1"
    ).fetchone()


def _compare_clean_demand(connection, cleaned_path):
    with closing(open_cleaned(cleaned_path)) as cleaned:
        expected = cleaned.execute("""
            SELECT unixepoch(interval_at), intervention, unixepoch(last_changed_at),
                   unixepoch(report_created_at), demand_mw
            FROM demand WHERE interval_at >= ? AND interval_at < ? ORDER BY interval_at
        """, (TRAINING_START, VALIDATION_STOP))
        selected = connection.execute(
            "SELECT slot, intervention, changed, created, demand FROM supply ORDER BY slot"
        )
        rows = 0
        for actual, historical in zip_longest(selected, expected):
            if actual != historical:
                raise ValueError(f"Supply physical row differs from cleaned demand: {actual!r} != {historical!r}")
            rows += 1
    return rows


def build_supply_source(destination=SUPPLY_SOURCE_DB, *, cleaned_path=CLEAN_DB, manifest_path=MANIFEST, entries=None):
    """Stage observed October 2021–November 2026 supply and check the chosen run against demand."""
    entries = _archive_entries(manifest_path) if entries is None else entries
    counts = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        with closing(sqlite3.connect(staged)) as connection:
            _select_physical_supply(connection, entries, counts)
            counts["matched_clean_demand_rows"] = _compare_clean_demand(connection, cleaned_path)
            report = {
                "monthly_archives": counts[_DISPATCH_TABLE],
                "november_daily_archives": counts[_NOVEMBER_DAILY_SOURCE],
                "source_rows": counts["source_rows"],
                "out_of_range_rows": counts["out_of_range_rows"],
                "exact_duplicate_rows": counts["exact_duplicate_rows"],
                "selected_intervention_rows": counts["selected_intervention_rows"],
                "matched_clean_demand_rows": counts["matched_clean_demand_rows"],
                "alternate_rows_omitted": counts["source_rows"] - counts["exact_duplicate_rows"]
                - counts["matched_clean_demand_rows"],
            }
            connection.execute("INSERT INTO source_report VALUES (?)", (json.dumps(report),))
            connection.commit()
        staged.replace(destination)
    return report


def load_supply_history(start, stop, *, source_path=SUPPLY_SOURCE_DB):
    """Return observed nonblank {variable: {settlement: (MW, LASTCHANGED)}} for [start, stop)."""
    history = {name: {} for name in SUPPLY_NAMES}
    with closing(open_cleaned(source_path)) as connection:
        for slot, changed, *values in connection.execute(f"""
            SELECT slot, changed, {_VALUES_SQL} FROM supply WHERE slot >= ? AND slot < ? ORDER BY slot
        """, (_epoch(start), _epoch(stop))):
            for series, value in zip(history.values(), values, strict=True):
                if value is not None:
                    series[slot] = (value, changed)
    return history


def _supply_value_as_of(history, slot, origin):
    row = history.get(slot)
    if row is None:
        return None
    value, changed = row
    if changed is not None and changed <= slot + LATE_UPDATE_LIMIT and max(slot, changed + BUFFER) <= origin:
        return value
    return None


def iter_feature_set_c(prices, demand, supply, *, last_origin=None):
    """Yield the shared Feature Set B rows with 15 as-of supply features."""
    histories = [supply.get(name, {}) for name in SUPPLY_NAMES]
    earliest_slots = [min(history, default=None) for history in histories]
    latest_slots = [None] * len(SUPPLY_NAMES)
    previous_origin = None
    for origin, features in iter_feature_set_b(prices, demand, last_origin=last_origin):
        supply_features = dict.fromkeys(SUPPLY_FEATURES)
        for index, (name, history, earliest) in enumerate(zip(SUPPLY_NAMES, histories, earliest_slots, strict=True)):
            if earliest is None:
                continue
            latest = latest_slots[index]
            search_start = earliest if latest is None else latest + INTERVAL
            if previous_origin is not None:
                # Older slots were already eligible or permanently excluded at the previous cutoff.
                search_start = max(search_start, previous_origin - LATE_UPDATE_LIMIT - BUFFER + INTERVAL)
            for slot in range(origin, search_start - 1, -INTERVAL):
                if _supply_value_as_of(history, slot, origin) is not None:
                    latest = latest_slots[index] = slot
                    break
            if latest is None:
                continue
            supply_features[f"{name}_current"] = history[latest][0]
            supply_features[f"{name}_lag_30m"] = _supply_value_as_of(history, latest - 6 * INTERVAL, origin)
            rolling = [
                _supply_value_as_of(history, slot, origin)
                for slot in range(latest - HOUR + INTERVAL, latest + 1, INTERVAL)
            ]
            if None not in rolling:
                supply_features[f"{name}_mean_60m"] = fsum(rolling) / len(rolling)
        previous_origin = origin
        yield origin, features | supply_features


def _timestamp(slot):
    return datetime.fromtimestamp(slot, AEST).isoformat(sep=" ") if slot is not None else None


def _audit_supply_coverage(connection, start, stop):
    fields = ", ".join(
        f"count({name}), min({name}), max({name}), coalesce(sum({name} = 0), 0)"
        for name in SUPPLY_NAMES
    )
    first, last = _epoch(start), _epoch(stop)
    slots, first_slot, last_slot, *field_counts = connection.execute(f"""
        SELECT count(*), min(slot), max(slot), {fields} FROM supply WHERE slot >= ? AND slot < ?
    """, (first, last)).fetchone()
    coverage = {
        "start": start,
        "stop_exclusive": stop,
        "expected_slots": (last - first) // INTERVAL,
        "source_slots": slots,
        "missing_settlement_slots": (last - first) // INTERVAL - slots,
        "first_settlement": _timestamp(first_slot),
        "last_settlement": _timestamp(last_slot),
        "fields": {},
    }
    for name, (present, min_mw, max_mw, zero_mw) in zip(SUPPLY_NAMES, batched(field_counts, 4), strict=True):
        coverage["fields"][name] = {
            "source_column": SUPPLY_FIELDS[name],
            "populated_slots": present,
            "missing_values_on_source_slots": slots - present,
            "min_mw": min_mw,
            "max_mw": max_mw,
            "zero_value_slots": zero_mw,
        }
    return coverage


def _audit_supply_timing(connection, start, stop):
    offsets, report_offsets, report_delays = [], [], []
    missing, reports_after_estimated_availability, reports_after_first_cutoff = 0, 0, 0
    for slot, changed, created in connection.execute("""
        SELECT slot, changed, created FROM supply WHERE slot >= ? AND slot < ?
    """, (_epoch(start), _epoch(stop))):
        if changed is None:
            missing += 1
        else:
            offsets.append(changed - slot)
        if created is not None:
            report_offsets.append(created - slot)
            if changed is not None:
                report_delays.append(created - changed)
                if changed - slot <= LATE_UPDATE_LIMIT:
                    ready = max(slot, changed + BUFFER)
                    first_cutoff = (ready + INTERVAL - 1) // INTERVAL * INTERVAL
                    reports_after_estimated_availability += created > ready
                    reports_after_first_cutoff += created > first_cutoff
    return {
        "start": start,
        "stop_exclusive": stop,
        "buffer_seconds": BUFFER,
        "late_update_limit_seconds": LATE_UPDATE_LIMIT,
        "missing_lastchanged": missing,
        "late_updates_excluded": sum(offset > LATE_UPDATE_LIMIT for offset in offsets),
        "eligible_at_settlement": sum(offset <= -BUFFER for offset in offsets),
        "lastchanged_seconds_from_settlement": _seconds_summary(offsets),
        "archive_report_creation": {
            "rows": len(report_offsets),
            "seconds_from_settlement": _seconds_summary(report_offsets),
            "seconds_after_lastchanged": _seconds_summary(report_delays),
            "rows_after_estimated_availability": reports_after_estimated_availability,
            "rows_after_first_eligible_cutoff": reports_after_first_cutoff,
        },
        "timing_note": (
            "The archive rule estimates availability from LASTCHANGED. Historical monthly files lack report "
            "creation timestamps. DispatchIS report creation is distinct from first public retrieval."
        ),
    }


def build_supply_dataset(destination=SUPPLY_DATASET_DB, *, cleaned_path=CLEAN_DB, source_path=SUPPLY_SOURCE_DB):
    """Prepare training and November validation with unchanged Feature Set B inputs and labels."""
    start, stop = DEMAND_SPLITS[0][1], DEMAND_SPLITS[-1][2]
    if not source_path.exists():
        build_supply_source(source_path, cleaned_path=cleaned_path)
    supply = load_supply_history(start, stop, source_path=source_path)
    with closing(open_cleaned(source_path)) as connection:
        (source_report,) = connection.execute("SELECT report FROM source_report").fetchone()
        coverage = _audit_supply_coverage(connection, start, stop)
        for name, split_start, split_stop in DEMAND_SPLITS:
            coverage[name] = _audit_supply_coverage(connection, split_start, split_stop)
        timing = _audit_supply_timing(connection, start, stop)
    with closing(open_cleaned(cleaned_path)) as connection:
        prices = load_price_history(connection, start, stop)
        demand = load_demand_history(connection, start, stop)

    last_price = max(prices, default=0)
    cutoff_bounds = {
        name: (
            _epoch(split_start) - INTERVAL,
            min(last_price, _epoch(split_stop) - 1) - HORIZON * INTERVAL,
        ) for name, split_start, split_stop in DEMAND_SPLITS
    }
    exclusions = {name: {
        "supply_input_skips": 0,
        "supply_only_input_skips": 0,
        "missing_by_supply_feature": dict.fromkeys(SUPPLY_FEATURES, 0),
    } for name in cutoff_bounds}

    def feature_rows():
        for origin, features in iter_feature_set_c(prices, demand, supply, last_origin=last_price - INTERVAL):
            missing = [feature for feature in SUPPLY_FEATURES if features[feature] is None]
            if missing:
                for name, (first, last) in cutoff_bounds.items():
                    if first <= origin <= last:
                        excluded = exclusions[name]
                        excluded["supply_input_skips"] += 1
                        excluded["supply_only_input_skips"] += all(
                            features[feature] is not None for feature in FEATURE_SET_B_COLUMNS
                        )
                        for feature in missing:
                            excluded["missing_by_supply_feature"][feature] += 1
            yield origin, features

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        report = prepare_dataset(prices, feature_rows(), FEATURE_SET_C_COLUMNS, staged, splits=DEMAND_SPLITS)
        for name in cutoff_bounds:
            report[name].update(exclusions[name])
        report.update(supply_source=json.loads(source_report), supply_coverage=coverage, supply_timing=timing)
        with closing(sqlite3.connect(staged)) as connection:
            connection.execute("UPDATE dataset_report SET report = ?", (json.dumps(report),))
            connection.commit()
        staged.replace(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="Rebuild the staged supply source.")
    args = parser.parse_args()
    print(json.dumps(build_supply_source() if args.source_only else build_supply_dataset(), indent=2))
