"""Prepare aligned Feature Set A inputs and 12 actual prices per window."""

import json
import sqlite3
from bisect import bisect_right
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from aemo_cleaning import open_cleaned
from aemo_features import (
    AEST,
    FEATURES,
    HORIZON,
    INTERVAL,
    TRAINING_START,
    TRAINING_STOP,
    iter_feature_candidates,
    load_price_history,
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


def _make_schema(connection):
    columns = [
        f"{column} {'INTEGER' if column in ('hour_of_day', 'day_of_week') else 'REAL'} NOT NULL"
        for column in FEATURES
    ]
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
            SELECT split, prediction_at, {", ".join(FEATURES)}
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


def _prepared_rows(prices, splits, summary, unavailable):
    if not prices:
        return
    starts = [int(datetime.fromisoformat(start).timestamp()) for _, start, _ in splits]
    stops = [int(datetime.fromisoformat(stop).timestamp()) for _, _, stop in splits]
    last_observed_slot = max(prices)
    for _, _, x, targets in iter_feature_candidates(prices, last_origin=last_observed_slot - INTERVAL):
        first, last = targets[0], targets[-1]
        index = bisect_right(stops, first)
        if index == len(splits) or first < starts[index]:
            continue
        name = splits[index][0]
        report = summary[name]
        fits = last < stops[index] and last <= last_observed_slot
        complete = fits and all(slot in prices for slot in targets)
        missing = [feature for feature in FEATURES if x[feature] is None]
        if missing:
            report["unavailable_input_timestamps"] += 1
            if name != "train":
                unavailable.append((name, x["prediction_at"], _aest(first), ", ".join(missing), int(complete)))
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
            name, x["prediction_at"], target_start, target_end,
            *(x[feature] for feature in FEATURES),
            *(prices[slot][0] for slot in targets),
        )


def build_dataset(prices=None, destination=DATASET_DB, *, splits=SPLITS):
    """Write X and Y as chronological views of the same prepared rows."""
    if prices is None:
        with closing(open_cleaned()) as connection:
            prices = load_price_history(connection, splits[0][1], splits[-1][2])
    summary = {
        name: {
            "x_shape": [0, len(FEATURES)],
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
            _make_schema(connection)
            parameters = ", ".join(["?"] * (4 + len(FEATURES) + len(TARGETS)))
            connection.executemany(
                f"INSERT INTO windows VALUES ({parameters})",
                _prepared_rows(prices, splits, summary, unavailable),
            )
            connection.executemany("INSERT INTO unavailable_inputs VALUES (?, ?, ?, ?, ?)", unavailable)
            connection.execute("INSERT INTO dataset_report VALUES (?)", (json.dumps(summary),))
            connection.commit()
        staged_path.replace(destination)
    return summary


def open_dataset(path=DATASET_DB):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


if __name__ == "__main__":
    print(json.dumps(build_dataset(), indent=2))
