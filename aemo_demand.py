"""Build Feature Set B from as-of Queensland price and demand observations."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from math import fsum
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from aemo_acquisition import raw_rows, record
from aemo_cleaning import CLEAN_DB, market_time, open_cleaned
from aemo_dataset import DATASET_DB, SPLITS, prepare_dataset
from aemo_features import (
    BUFFER,
    DAY,
    FEATURE_COLUMNS,
    HORIZON,
    HOUR,
    INTERVAL,
    LATE_UPDATE_LIMIT,
    historical_price_availability,
    iter_price_features,
    load_price_history,
)


DEMAND_DATASET_DB = DATASET_DB.with_name("feature_set_b.sqlite3")
DEMAND_SPLITS = SPLITS[:2]
AVAILABILITY_ROOT = DATASET_DB.parent.parent / "availability"
DEMAND_LAGS = {
    "demand_lag_5m": INTERVAL,
    "demand_lag_30m": 6 * INTERVAL,
    "demand_lag_60m": HOUR,
    "demand_lag_24h": DAY,
}
DEMAND_FEATURES = ("demand_current", *DEMAND_LAGS, "demand_mean_60m")
FEATURE_SET_B_COLUMNS = FEATURE_COLUMNS | dict.fromkeys(DEMAND_FEATURES, "REAL")


def load_demand_history(connection, start, stop):
    """Load {settlement epoch: (demand MW, LASTCHANGED epoch)} for [start, stop)."""
    return {
        slot: (demand, changed)
        for slot, demand, changed in connection.execute("""
            SELECT unixepoch(interval_at), demand_mw, unixepoch(last_changed_at)
            FROM demand WHERE interval_at >= ? AND interval_at < ?
        """, (start, stop))
    }


def historical_demand_availability(demand):
    """Map demand slots to first eligible cutoffs under the dispatch availability rule."""
    return historical_price_availability(demand)


def iter_feature_set_b(prices, demand, *, last_origin=None):
    """Yield cutoff epochs and Feature Set A columns plus as-of demand columns."""
    available_at = historical_demand_availability(demand)
    events = iter(sorted((ready, slot) for slot, ready in available_at.items()))
    event = next(events, None)
    latest = None

    def demand_as_of(slot, origin):
        ready = available_at.get(slot)
        return demand[slot][0] if ready is not None and ready <= origin else None

    for origin, _, features in iter_price_features(prices, last_origin=last_origin):
        while event is not None and event[0] <= origin:
            latest = event[1] if latest is None else max(latest, event[1])
            event = next(events, None)
        demand_features = dict.fromkeys(DEMAND_FEATURES)
        if latest is not None:
            demand_features["demand_current"] = demand[latest][0]
            demand_features.update({
                name: demand_as_of(latest - lag, origin) for name, lag in DEMAND_LAGS.items()
            })
            rolling = [
                demand_as_of(slot, origin)
                for slot in range(latest - HOUR + INTERVAL, latest + 1, INTERVAL)
            ]
            if None not in rolling:
                demand_features["demand_mean_60m"] = fsum(rolling) / len(rolling)
        yield origin, features | demand_features


def _seconds_summary(values):
    if not values:
        return None
    return {
        "min": round(min(values), 3),
        "median": round(median(values), 3),
        "max": round(max(values), 3),
    }


def _live_demand_timing(availability_root):
    delays_from_change, delays_from_creation, leads_to_settlement = [], [], []
    captures = 0
    for records_path in sorted(availability_root.glob("*/records.jsonl")):
        first_downloads = {}
        with records_path.open() as file:
            for line in file:
                captured = json.loads(line)
                if captured["endpoint"] == "dispatch":
                    first_downloads[captured["report"]] = datetime.fromisoformat(
                        captured["first_successful_download_utc"]
                    )
        previous_count = len(delays_from_change)
        for filename, downloaded in first_downloads.items():
            path = (records_path.parent / "reports" / filename).resolve()
            if not path.is_file():
                continue
            selected = {}
            for _, columns, target, _, issued, line in raw_rows(
                {"source": "DISPATCHIS_current", "path": path}, ("DISPATCHREGIONSUM",),
            ):
                fields = record(columns, line, issued)
                intervention = int(fields["INTERVENTION"])
                if target not in selected or intervention > selected[target][0]:
                    selected[target] = (intervention, fields["LASTCHANGED"], issued)
            for target, (_, changed, issued) in selected.items():
                if not changed or not issued:
                    continue
                settlement = market_time(target.decode(), interval=True)[0]
                delays_from_change.append((downloaded - market_time(changed)[0]).total_seconds())
                delays_from_creation.append((downloaded - market_time(issued)[0]).total_seconds())
                leads_to_settlement.append((settlement - downloaded).total_seconds())
        captures += len(delays_from_change) > previous_count
    return {
        "captures": captures,
        "rows": len(delays_from_change),
        "seconds_after_lastchanged": _seconds_summary(delays_from_change),
        "seconds_after_report_creation": _seconds_summary(delays_from_creation),
        "seconds_before_settlement": _seconds_summary(leads_to_settlement),
    }


def audit_demand_timing(connection, demand, start, stop, *, availability_root=AVAILABILITY_ROOT):
    """Summarize archive timing and any recorded live demand retrieval evidence."""
    offsets = [changed - slot for slot, (_, changed) in demand.items() if changed is not None]
    report_offsets, report_delays = [], []
    reports_after_estimated_availability = 0
    for slot, changed, created in connection.execute("""
        SELECT unixepoch(interval_at), unixepoch(last_changed_at), unixepoch(report_created_at)
        FROM demand WHERE interval_at >= ? AND interval_at < ? AND report_created_at IS NOT NULL
    """, (start, stop)):
        report_offsets.append(created - slot)
        if changed is not None:
            report_delays.append(created - changed)
            if changed - slot <= LATE_UPDATE_LIMIT:
                reports_after_estimated_availability += created > max(slot, changed + BUFFER)
    expected_slots = (datetime.fromisoformat(stop) - datetime.fromisoformat(start)).total_seconds() / INTERVAL
    return {
        "start": start,
        "stop_exclusive": stop,
        "source_slots": len(demand),
        "missing_settlement_slots": int(expected_slots) - len(demand),
        "missing_lastchanged": len(demand) - len(offsets),
        "late_updates_excluded": sum(offset > LATE_UPDATE_LIMIT for offset in offsets),
        "eligible_at_settlement": sum(offset <= -BUFFER for offset in offsets),
        "buffer_seconds": BUFFER,
        "late_update_limit_seconds": LATE_UPDATE_LIMIT,
        "lastchanged_seconds_from_settlement": _seconds_summary(offsets),
        "archive_report_creation": {
            "rows": len(report_offsets),
            "seconds_from_settlement": _seconds_summary(report_offsets),
            "seconds_after_lastchanged": _seconds_summary(report_delays),
            "rows_after_estimated_availability": reports_after_estimated_availability,
        },
        "prior_live_capture": _live_demand_timing(availability_root),
    }


def build_demand_dataset(
    destination=DEMAND_DATASET_DB, *, cleaned_path=CLEAN_DB, availability_root=AVAILABILITY_ROOT,
):
    """Prepare Feature Set B using only the existing training and validation periods."""
    start, stop = DEMAND_SPLITS[0][1], DEMAND_SPLITS[-1][2]
    with closing(open_cleaned(cleaned_path)) as connection:
        prices = load_price_history(connection, start, stop)
        demand = load_demand_history(connection, start, stop)
        timing_audit = audit_demand_timing(connection, demand, start, stop, availability_root=availability_root)

    last_price = max(prices, default=0)
    cutoff_bounds = {
        name: (
            int(datetime.fromisoformat(split_start).timestamp()) - INTERVAL,
            min(last_price, int(datetime.fromisoformat(split_stop).timestamp()) - 1) - HORIZON * INTERVAL,
        ) for name, split_start, split_stop in DEMAND_SPLITS
    }
    exclusions = {name: {
        "demand_input_skips": 0,
        "demand_only_input_skips": 0,
        "missing_by_demand_feature": dict.fromkeys(DEMAND_FEATURES, 0),
    } for name in cutoff_bounds}

    def feature_rows():
        for origin, features in iter_feature_set_b(prices, demand, last_origin=last_price - INTERVAL):
            missing = [name for name in DEMAND_FEATURES if features[name] is None]
            if missing:
                for name, (first, last) in cutoff_bounds.items():
                    if first <= origin <= last:
                        report = exclusions[name]
                        report["demand_input_skips"] += 1
                        report["demand_only_input_skips"] += all(
                            features[feature] is not None for feature in FEATURE_COLUMNS
                        )
                        for feature in missing:
                            report["missing_by_demand_feature"][feature] += 1
            yield origin, features

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged_path = Path(directory) / destination.name
        reports = prepare_dataset(prices, feature_rows(), FEATURE_SET_B_COLUMNS, staged_path, splits=DEMAND_SPLITS)
        for name in cutoff_bounds:
            reports[name].update(exclusions[name])
        reports["demand_timing"] = timing_audit
        with closing(sqlite3.connect(staged_path)) as connection:
            connection.execute("UPDATE dataset_report SET report = ?", (json.dumps(reports),))
            connection.commit()
        staged_path.replace(destination)
    return reports


if __name__ == "__main__":
    print(json.dumps(build_demand_dataset(), indent=2))
