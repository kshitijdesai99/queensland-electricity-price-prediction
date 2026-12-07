"""Prepare chronological feature matrices and their 12 actual price targets."""

import json
import sqlite3
from bisect import bisect_right
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from aemo_cleaning import open_cleaned
from aemo_features import (
    AEST,
    FEATURE_COLUMNS,
    HORIZON,
    INTERVAL,
    TRAINING_START,
    TRAINING_STOP,
    iter_price_features,
    load_price_history,
    target_slots,
)


VALIDATION_STOP = "2026-12-01 00:00:00+10:00"
TEST_STOP = "2026-12-07 00:00:00+10:00"
SPLITS = (
    ("train", TRAINING_START, TRAINING_STOP),
    ("validation", TRAINING_STOP, VALIDATION_STOP),
    ("test", VALIDATION_STOP, TEST_STOP),
)
TARGETS = tuple(f"y_{step * 5:02}m" for step in range(1, HORIZON + 1))
DATASET_DB = Path(__file__).resolve().parent / "data" / "prepared" / "feature_set_a.sqlite3"


def _aest(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


def _make_schema(connection, feature_columns):
    reserved = {"split", "prediction_at", "target_start", "target_end", *TARGETS}
    names = [name.casefold() for name in feature_columns]
    if not names or len(names) != len(set(names)) or reserved.intersection(names):
        raise ValueError("Feature names must be nonempty, unique and distinct from metadata and targets")
    if any(not name.isidentifier() or kind not in ("INTEGER", "REAL") for name, kind in feature_columns.items()):
        raise ValueError("Expected feature identifiers with INTEGER or REAL column types")
    feature_sql = ", ".join(f'"{column}"' for column in feature_columns)
    columns = [f'"{column}" {kind} NOT NULL' for column, kind in feature_columns.items()]
    columns.extend(f"{column} REAL NOT NULL" for column in TARGETS)
    connection.executescript(f"""
        CREATE TABLE windows (
            split TEXT NOT NULL,
            prediction_at TEXT PRIMARY KEY,
            target_start TEXT NOT NULL,
            target_end TEXT NOT NULL,
            {", ".join(columns)}
        ) STRICT, WITHOUT ROWID;
        CREATE VIEW X AS
            SELECT split, prediction_at, {feature_sql}
            FROM windows ORDER BY prediction_at;
        CREATE VIEW Y AS
            SELECT split, prediction_at, target_start, target_end, {", ".join(TARGETS)}
            FROM windows ORDER BY prediction_at;
        CREATE TABLE unavailable_inputs (
            split TEXT NOT NULL,
            prediction_at TEXT PRIMARY KEY,
            target_start TEXT NOT NULL,
            missing_features TEXT NOT NULL,
            complete_target_window INTEGER NOT NULL
        ) STRICT, WITHOUT ROWID;
        CREATE TABLE dataset_report (report TEXT NOT NULL);
    """)


def _prepared_rows(prices, feature_rows, feature_names, splits, summary, unavailable):
    if not prices:
        return
    starts = [int(datetime.fromisoformat(start).timestamp()) for _, start, _ in splits]
    stops = [int(datetime.fromisoformat(stop).timestamp()) for _, _, stop in splits]
    last_observed_slot = max(prices)
    previous_origin = None
    for origin, features in feature_rows:
        if origin % INTERVAL or (previous_origin is not None and origin <= previous_origin):
            raise ValueError("Feature cutoffs must be unique, chronological five-minute timestamps")
        previous_origin = origin
        targets = target_slots(origin)
        first, last = targets[0], targets[-1]
        index = bisect_right(stops, first)
        if index == len(splits) or first < starts[index]:
            continue
        name = splits[index][0]
        report = summary[name]
        fits = last < stops[index] and last <= last_observed_slot
        complete = fits and all(slot in prices for slot in targets)
        missing = [feature for feature in feature_names if features.get(feature) is None]
        if missing:
            report["unavailable_input_timestamps"] += 1
            if name != "train":
                unavailable.append((name, _aest(origin), _aest(first), ", ".join(missing), int(complete)))
        if not fits:
            report["target_boundary_skips"] += 1
            continue
        report["candidate_windows"] += 1
        if missing:
            report["input_skips"] += 1
            continue
        if not complete:
            report["target_gap_skips"] += 1
            continue

        report["x_shape"][0] += 1
        report["y_shape"][0] += 1
        target_start, target_end = _aest(first), _aest(last)
        if report["first_label"] is None:
            report["first_label"] = target_start
        report["last_label"] = target_end
        yield (
            name, _aest(origin), target_start, target_end,
            *(features[feature] for feature in feature_names),
            *(prices[slot][0] for slot in targets),
        )


def prepare_dataset(prices, feature_rows, feature_columns, destination, *, splits=SPLITS):
    """Write X and Y from chronological (epoch seconds, feature values) rows.

    Feature columns map names to INTEGER or REAL. Supply finite numeric values,
    with a missing key or None for an unavailable feature.
    """
    feature_names = tuple(feature_columns)
    summary = {
        name: {
            "x_shape": [0, len(feature_names)],
            "y_shape": [0, len(TARGETS)],
            "x_missing_values": 0,
            "y_missing_values": 0,
            "candidate_windows": 0,
            "input_skips": 0,
            "unavailable_input_timestamps": 0,
            "target_gap_skips": 0,
            "target_boundary_skips": 0,
            "first_label": None,
            "last_label": None,
        }
        for name, _, _ in splits
    }
    unavailable = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as working:
        staged_path = Path(working) / destination.name
        with closing(sqlite3.connect(staged_path)) as connection:
            _make_schema(connection, feature_columns)
            parameters = ", ".join(["?"] * (4 + len(feature_names) + len(TARGETS)))
            connection.executemany(
                f"INSERT INTO windows VALUES ({parameters})",
                _prepared_rows(prices, feature_rows, feature_names, splits, summary, unavailable),
            )
            connection.executemany("INSERT INTO unavailable_inputs VALUES (?, ?, ?, ?, ?)", unavailable)
            connection.execute("INSERT INTO dataset_report VALUES (?)", (json.dumps(summary),))
            connection.commit()
        staged_path.replace(destination)
    return summary


def build_dataset(prices=None, destination=DATASET_DB, *, splits=SPLITS):
    """Build the existing Feature Set A dataset through the shared writer."""
    if prices is None:
        with closing(open_cleaned()) as connection:
            prices = load_price_history(connection, splits[0][1], splits[-1][2])
    last_origin = max(prices, default=0) - INTERVAL
    rows = ((origin, features) for origin, _, features in iter_price_features(prices, last_origin=last_origin))
    return prepare_dataset(prices, rows, FEATURE_COLUMNS, destination, splits=splits)


def open_dataset(path=DATASET_DB):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def prepared_feature_names(connection):
    return tuple(
        row[1] for row in connection.execute("PRAGMA table_info(X)")
        if row[1] not in ("split", "prediction_at")
    )


def iter_prepared_xy(connection, feature_names, split, start, stop, *, latest=None):
    """Read one split in order, optionally keeping only its newest rows."""
    feature_sql = ", ".join('"' + name.replace('"', '""') + '"' for name in feature_names)
    bounds = tuple(
        (datetime.fromisoformat(boundary) - timedelta(seconds=INTERVAL)).isoformat(sep=" ")
        for boundary in (start, stop)
    )
    order = "ORDER BY prediction_at" if latest is None else "ORDER BY prediction_at DESC LIMIT ?"
    parameters = (split, *bounds) if latest is None else (split, *bounds, latest)
    rows = connection.execute(f"""
        SELECT unixepoch(prediction_at), {feature_sql}, {", ".join(TARGETS)}
        FROM windows WHERE split = ? AND prediction_at >= ? AND prediction_at < ?
        {order}
    """, parameters)
    return rows if latest is None else reversed(rows.fetchall())


if __name__ == "__main__":
    print(json.dumps(build_dataset(), indent=2))
