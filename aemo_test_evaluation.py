"""Task 11 — Independent test evaluation on 1–6 December 2026."""

import argparse
import csv
import json
import resource
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from hashlib import blake2b
from itertools import zip_longest
from math import isfinite
from pathlib import Path
from re import search
from statistics import fmean, median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np

from aemo_acquisition import MANIFEST, raw_rows
from aemo_baseline import predict_persistence
from aemo_chronos import GIB
from aemo_chronos_demand import (
    CHECKPOINT,
    CONTEXT_SLOTS,
    REVISION,
    chronos_inference_device,
    predict_chronos2_covariates,
)
from aemo_chronos_supply import BATCH_WINDOWS as CHRONOS_BATCH_WINDOWS
from aemo_cleaning import CLEAN_DB, market_time, open_cleaned
from aemo_dataset import (
    DATASET_DB,
    TEST_STOP,
    VALIDATION_STOP,
    iter_prepared_xy,
    open_dataset,
    prepare_dataset,
    prepared_feature_names,
)
from aemo_demand import load_demand_history
from aemo_evaluation import align_forecasts, compare_forecasts, score_mae
from aemo_feature_b_tabular import HISTORY_DAYS, XGBOOST_PARAMS, write_worker_report
from aemo_features import (
    AEST,
    BUFFER,
    HORIZON,
    INTERVAL,
    load_price_history,
    price_grid,
    target_slots,
)
from aemo_supply import (
    FEATURE_SET_C_COLUMNS,
    SUPPLY_DATASET_DB,
    SUPPLY_FIELDS,
    SUPPLY_NAMES,
    SUPPLY_SOURCE_DB,
    _audit_supply_coverage,
    _audit_supply_timing,
    iter_feature_set_c,
    load_supply_history,
)


DECEMBER_SUPPLY_DB = CLEAN_DB.with_name("dispatch_supply_qld1_december.sqlite3")
TEST_DATASET_DB = DATASET_DB.with_name("test_feature_set_c.sqlite3")
XGBOOST_TEST_REPORT = DATASET_DB.with_name("test_xgboost_c.json")
CHRONOS_TEST_REPORT = DATASET_DB.with_name("test_chronos_c.json")
TEST_REPORT_PATH = DATASET_DB.with_name("test_evaluation.json")

_DISPATCH_TABLE = "DISPATCHREGIONSUM"
_DECEMBER_SOURCES = ("DISPATCHIS_daily", "DISPATCHIS_current")
_VALUES_SQL = ", ".join(SUPPLY_NAMES)

REFIT_TRAIN_START = (datetime.fromisoformat(VALIDATION_STOP) - timedelta(days=HISTORY_DAYS)).isoformat(sep=" ")
HISTORY_WARMUP_START = (datetime.fromisoformat(REFIT_TRAIN_START) - timedelta(days=2)).isoformat(sep=" ")
TEST_TRAINING_CUTOFF = (datetime.fromisoformat(VALIDATION_STOP) - timedelta(seconds=INTERVAL)).isoformat(sep=" ")
TEST_SPLITS = (
    ("train", REFIT_TRAIN_START, VALIDATION_STOP),
    ("test", VALIDATION_STOP, TEST_STOP),
)
MODEL_ORDER = ("Chronos-2 C", "XGBoost C", "Persistence", "AEMO")


def _epoch(iso_timestamp):
    parsed = datetime.fromisoformat(iso_timestamp)
    if parsed.tzinfo is None:
        raise ValueError("Expected a timezone-aware ISO timestamp")
    return int(parsed.timestamp())


def _aest(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


def _archive_epoch(timestamp, *, interval=False):
    return int(market_time(timestamp, interval=interval)[0].timestamp()) if timestamp else None


def _december_archive_entries(manifest_path):
    entries = []
    daily_days = set()
    current_count = 0
    for entry in json.loads(manifest_path.read_text()):
        filename = Path(entry["path"]).name
        if entry["source"] == "DISPATCHIS_daily":
            match = search(r"^PUBLIC_DISPATCHIS_(20261130|202612\d{2})\.zip$", filename)
            if match is not None:
                if match[1].startswith("202612"):
                    daily_days.add(match[1])
                entries.append(entry)
        elif entry["source"] == "DISPATCHIS_current":
            if search(r"^PUBLIC_DISPATCHIS_202612\d{6}_.*\.zip$", filename) is not None:
                current_count += 1
                entries.append(entry)
    if not entries:
        raise ValueError("No December DISPATCHIS archives found in manifest")
    return entries, sorted(daily_days), current_count


def _december_supply_rows(entries, counts, *, start_iso=VALIDATION_STOP, stop_iso=TEST_STOP):
    start = datetime.fromisoformat(start_iso).strftime("%Y/%m/%d %H:%M:%S").encode()
    stop = datetime.fromisoformat(stop_iso).strftime("%Y/%m/%d %H:%M:%S").encode()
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
                signature = blake2b("\0".join(fields[1:]).encode(), digest_size=16).digest()
                changed = _archive_epoch(fields[index["LASTCHANGED"]]) if "LASTCHANGED" in index else None
                issue = _archive_epoch(created)
            except (IndexError, KeyError, ValueError) as error:
                raise ValueError(f"{_DISPATCH_TABLE} in {entry['path']} at {target!r}: {error}") from error
            counts["source_rows"] += 1
            yield (*key, changed, issue, demand, *values, signature)


def _select_physical_december_supply(connection, entries, counts, *, start_iso=VALIDATION_STOP, stop_iso=TEST_STOP):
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
    """, _december_supply_rows(entries, counts, start_iso=start_iso, stop_iso=stop_iso))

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


def _compare_december_clean_demand(connection, cleaned_path, *, start_iso=VALIDATION_STOP, stop_iso=TEST_STOP):
    with closing(open_cleaned(cleaned_path)) as cleaned:
        expected = cleaned.execute("""
            SELECT unixepoch(interval_at), intervention, unixepoch(last_changed_at),
                   unixepoch(report_created_at), demand_mw
            FROM demand WHERE interval_at >= ? AND interval_at < ? ORDER BY interval_at
        """, (start_iso, stop_iso))
        selected = connection.execute(
            "SELECT slot, intervention, changed, created, demand FROM supply ORDER BY slot"
        )
        rows = 0
        for actual, historical in zip_longest(selected, expected):
            if actual != historical:
                raise ValueError(f"December supply row differs from cleaned demand: {actual!r} != {historical!r}")
            rows += 1
    return rows


def build_december_supply_source(
    destination=DECEMBER_SUPPLY_DB, *, cleaned_path=CLEAN_DB, manifest_path=MANIFEST, entries=None,
    start_iso=VALIDATION_STOP, stop_iso=TEST_STOP,
):
    """Stage observed 1–6 December 2026 supply and verify physical runs against cleaned demand."""
    if entries is None:
        entries, daily_days, current_count = _december_archive_entries(manifest_path)
    else:
        daily_days, current_count = [], 0
    counts = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        with closing(sqlite3.connect(staged)) as connection:
            _select_physical_december_supply(connection, entries, counts, start_iso=start_iso, stop_iso=stop_iso)
            counts["matched_clean_demand_rows"] = _compare_december_clean_demand(
                connection, cleaned_path, start_iso=start_iso, stop_iso=stop_iso,
            )
            coverage = _audit_supply_coverage(connection, start_iso, stop_iso)
            timing = _audit_supply_timing(connection, start_iso, stop_iso)
            report = {
                "daily_archives": counts["DISPATCHIS_daily"],
                "current_archives": counts["DISPATCHIS_current"],
                "daily_dates": daily_days,
                "current_archive_count": current_count,
                "source_rows": counts["source_rows"],
                "out_of_range_rows": counts["out_of_range_rows"],
                "exact_duplicate_rows": counts["exact_duplicate_rows"],
                "selected_intervention_rows": counts["selected_intervention_rows"],
                "matched_clean_demand_rows": counts["matched_clean_demand_rows"],
                "coverage": coverage,
                "timing": timing,
            }
            connection.execute("INSERT INTO source_report VALUES (?)", (json.dumps(report),))
            connection.commit()
        staged.replace(destination)
    return report


def load_combined_supply_history(
    start, stop, *, base_source=SUPPLY_SOURCE_DB, december_source=DECEMBER_SUPPLY_DB,
):
    """Load supply history spanning pre-December and December staged databases."""
    history = {name: {} for name in SUPPLY_NAMES}
    if _epoch(start) < _epoch(VALIDATION_STOP):
        pre_stop = stop if _epoch(stop) <= _epoch(VALIDATION_STOP) else VALIDATION_STOP
        pre = load_supply_history(start, pre_stop, source_path=base_source)
        for name in SUPPLY_NAMES:
            history[name].update(pre[name])
    if _epoch(stop) > _epoch(VALIDATION_STOP):
        dec_start = start if _epoch(start) >= _epoch(VALIDATION_STOP) else VALIDATION_STOP
        dec = load_supply_history(dec_start, stop, source_path=december_source)
        for name in SUPPLY_NAMES:
            history[name].update(dec[name])
    return history


def target_available_by_cutoff(prices, targets, cutoff_epoch):
    """Return True iff every target interval is settled and available by cutoff_epoch."""
    for slot in targets:
        record = prices.get(slot)
        if record is None:
            return False
        _, changed = record
        if changed is None or max(slot, changed + BUFFER) > cutoff_epoch:
            return False
    return True


def build_test_feature_set_c(
    destination=TEST_DATASET_DB, *, cleaned_path=CLEAN_DB,
    base_source=SUPPLY_SOURCE_DB, december_source=DECEMBER_SUPPLY_DB,
):
    """Build the 90-day refit training split and December test split for Feature Set C."""
    if not december_source.exists():
        build_december_supply_source(december_source, cleaned_path=cleaned_path)
    supply = load_combined_supply_history(
        HISTORY_WARMUP_START, TEST_STOP, base_source=base_source, december_source=december_source,
    )
    with closing(open_cleaned(cleaned_path)) as cleaned:
        prices = load_price_history(cleaned, HISTORY_WARMUP_START, TEST_STOP)
        demand = load_demand_history(cleaned, HISTORY_WARMUP_START, TEST_STOP)
    last_price = max(prices, default=0)
    rows = iter_feature_set_c(prices, demand, supply, last_origin=last_price - INTERVAL)
    return prepare_dataset(prices, rows, FEATURE_SET_C_COLUMNS, destination, splits=TEST_SPLITS)


def load_test_xy(connection):
    """Read December test features and actual 12-step labels."""
    columns = prepared_feature_names(connection)
    rows = iter_prepared_xy(connection, columns, "test", VALIDATION_STOP, TEST_STOP)
    inputs, actuals = {}, {}
    for origin, *values in rows:
        inputs[origin] = dict(zip(columns, values[:len(columns)], strict=True))
        actuals[origin] = tuple(values[len(columns):])
    return inputs, actuals


def load_test_aemo(connection):
    """Stream AEMO P5MIN forecast targets within the 1–6 December test split."""
    return connection.execute("""
        SELECT unixepoch(run_at), unixepoch(target_at), unixepoch(issue_at), forecast_aud_mwh
        FROM forecasts
        WHERE run_at >= ? AND run_at < ? AND target_at >= ? AND target_at < ?
    """, (VALIDATION_STOP, TEST_STOP, VALIDATION_STOP, TEST_STOP))


def run_xgboost_test(
    *, dataset_path=TEST_DATASET_DB, cleaned_path=CLEAN_DB,
    training_cutoff=TEST_TRAINING_CUTOFF, log=print,
):
    """Refit locked XGBoost C on the most recent 90 days through 30 Nov and forecast December."""
    from aemo_xgboost import THREADS, fit_xgboost, predict_xgboost, xgboost_importance

    cutoff_epoch = _epoch(training_cutoff)
    with closing(open_cleaned(cleaned_path)) as cleaned:
        prices = load_price_history(cleaned, REFIT_TRAIN_START, VALIDATION_STOP)

    with closing(open_dataset(dataset_path)) as dataset:
        names = prepared_feature_names(dataset)
        if names != tuple(FEATURE_SET_C_COLUMNS):
            raise ValueError("Expected Feature Set C columns in test dataset")
        raw_training = list(iter_prepared_xy(dataset, names, "train", REFIT_TRAIN_START, VALIDATION_STOP))
        test_inputs, test_actuals = load_test_xy(dataset)

    training = []
    excluded_targets = []
    max_ready = None
    for row in raw_training:
        origin = row[0]
        targets = target_slots(origin)
        if not target_available_by_cutoff(prices, targets, cutoff_epoch):
            excluded_targets.append(_aest(origin))
            continue
        for slot in targets:
            ready = max(slot, prices[slot][1] + BUFFER)
            max_ready = ready if max_ready is None else max(max_ready, ready)
        training.append(row)

    if not training:
        raise ValueError("No eligible XGBoost training rows remain after target availability filtering")

    width = len(names)
    values = np.array([row[1:] for row in training], dtype=np.float32)
    x_train, y_train = values[:, :width], values[:, width:]
    origins = tuple(test_inputs)
    x_test = np.array([[row[name] for name in names] for row in test_inputs.values()], dtype=np.float32)

    log(
        f"XGBoost C · {len(x_train):,} training windows (excluded {len(excluded_targets)} with target "
        f"unavailable at {training_cutoff}) · {len(origins):,} test windows"
    )
    started = perf_counter()
    models = fit_xgboost(x_train, y_train, XGBOOST_PARAMS, feature_names=list(names))
    fit_seconds = perf_counter() - started
    started = perf_counter()
    forecasts = predict_xgboost(models, origins, x_test)
    inference_seconds = perf_counter() - started
    score = score_mae(forecasts, test_actuals)

    report = {
        "XGBoost C": {
            "history_days": HISTORY_DAYS,
            "training_start": REFIT_TRAIN_START,
            "training_cutoff": training_cutoff,
            "training_windows": len(training),
            "excluded_unavailable_target_windows": len(excluded_targets),
            "excluded_unavailable_target_origins": excluded_targets,
            "first_training_origin": _aest(training[0][0]),
            "last_training_origin": _aest(training[-1][0]),
            "last_training_target": _aest(target_slots(training[-1][0])[-1]),
            "max_training_target_ready_at": _aest(max_ready),
            "settings": dict(XGBOOST_PARAMS),
            "objective": "reg:absoluteerror",
            "tree_method": "hist",
            "threads": THREADS,
            "fit_seconds": fit_seconds,
            "inference_seconds": inference_seconds,
            "importance": xgboost_importance(models, names),
            **score,
        }
    }
    log(
        f"XGBoost C complete · MAE {score['overall_mae']:.3f} · "
        f"fit {fit_seconds:.2f} s · inference {inference_seconds:.4f} s"
    )
    return report, {"XGBoost C": forecasts}


def load_chronos_test_inputs(
    *, cleaned_path=CLEAN_DB, base_source=SUPPLY_SOURCE_DB, december_source=DECEMBER_SUPPLY_DB,
):
    """Load rolling 7-day price, demand and supply context plus December actual windows."""
    start_test = _epoch(VALIDATION_STOP) - INTERVAL
    first = start_test - (CONTEXT_SLOTS - 1) * INTERVAL
    history_start = _aest(first)
    with closing(open_cleaned(cleaned_path)) as cleaned:
        prices = load_price_history(cleaned, history_start, TEST_STOP)
        demand = load_demand_history(cleaned, history_start, TEST_STOP)
    supply = load_combined_supply_history(
        history_start, TEST_STOP, base_source=base_source, december_source=december_source,
    )
    if len(supply) != len(SUPPLY_NAMES) or not all(supply.values()):
        raise ValueError("Chronos-2 C requires observations for all five supply series")

    last_price = max(prices)
    candidates = range(start_test, last_price - HORIZON * INTERVAL + 1, INTERVAL)
    actuals = {
        origin: tuple(prices[target][0] for target in target_slots(origin))
        for origin in candidates if all(target in prices for target in target_slots(origin))
    }
    return first, prices, demand, supply, actuals


def run_chronos_test(
    *, cleaned_path=CLEAN_DB, base_source=SUPPLY_SOURCE_DB, december_source=DECEMBER_SUPPLY_DB,
    log=print,
):
    """Run frozen Chronos-2 C with 7-day rolling context over December test windows."""
    import torch
    from chronos import BaseChronosPipeline, __version__

    first, prices, demand, supply, actuals = load_chronos_test_inputs(
        cleaned_path=cleaned_path, base_source=base_source, december_source=december_source,
    )
    origins = np.fromiter(actuals, dtype=np.int64)
    last_origin = max(actuals)
    price_values, price_ready = price_grid(prices, first, last_origin)
    covariate_grids = {
        name: price_grid(history, first, last_origin)
        for name, history in {"demand_mw": demand, **supply}.items()
    }
    if any(np.isnan(values).all() for values, _ in covariate_grids.values()):
        raise ValueError("Each Chronos-2 C covariate needs eligible history")

    device, clear_cache, sample_memory = chronos_inference_device()
    pipeline = BaseChronosPipeline.from_pretrained(
        CHECKPOINT, revision=REVISION, device_map=device, dtype=torch.float32,
    )
    pipeline.model.eval().requires_grad_(False)
    if (
        pipeline.model_context_length < CONTEXT_SLOTS
        or pipeline.model_prediction_length < HORIZON
        or 0.5 not in pipeline.quantiles
    ):
        raise ValueError(f"{CHECKPOINT} does not support the requested context, horizon and median")

    clear_cache()
    log(f"Chronos-2 C · {device} · {len(origins):,} test windows · {CHRONOS_BATCH_WINDOWS} windows per batch")
    forecasts, elapsed, peak, masked_prices, masked_covariates = predict_chronos2_covariates(
        pipeline, price_values, price_ready, first, origins, CONTEXT_SLOTS,
        covariate_grids=covariate_grids, batch_windows=CHRONOS_BATCH_WINDOWS,
        sample_memory=sample_memory, log=log,
    )
    rss_scale = 1 if sys.platform == "darwin" else 1024
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale
    score = score_mae(forecasts, actuals)
    report = {
        "Chronos-2 C": {
            "checkpoint": CHECKPOINT,
            "revision": REVISION,
            "chronos_version": __version__,
            "torch_version": torch.__version__,
            "device": device,
            "dtype": "float32",
            "context_slots": CONTEXT_SLOTS,
            "context_days": CONTEXT_SLOTS * INTERVAL // 86400,
            "context_limit": pipeline.model_context_length,
            "prediction_limit": pipeline.model_prediction_length,
            "prediction_length": HORIZON,
            "batch_windows": CHRONOS_BATCH_WINDOWS,
            "price_masked_slots": masked_prices,
            "demand_masked_slots": masked_covariates["demand_mw"],
            "supply_masked_slots": {name: masked_covariates[name] for name in supply},
            "past_covariates": list(covariate_grids),
            "future_covariates": [],
            "cross_learning": False,
            "fit_seconds": 0.0,
            "inference_seconds": elapsed,
            "process_peak_rss_gib": rss_bytes / GIB,
            "peak_accelerator_gib": peak if device != "cpu" else None,
            **score,
        }
    }
    del pipeline
    clear_cache()
    log(f"Chronos-2 C complete · MAE {score['overall_mae']:.3f} · {elapsed:.2f} seconds")
    return report, {"Chronos-2 C": forecasts}


def improvement_over_aemo(scores):
    """Compute overall and per-horizon percentage MAE improvement over AEMO."""
    aemo = scores["AEMO"]
    result = {}
    for name, score in scores.items():
        result[name] = {
            "overall_pct": 100.0 * (aemo["overall_mae"] - score["overall_mae"]) / aemo["overall_mae"],
            "by_horizon_pct": [
                100.0 * (base - value) / base
                for base, value in zip(aemo["mae_by_horizon"], score["mae_by_horizon"], strict=True)
            ],
        }
    return result


def score_daily_mae(forecasts, actuals):
    """Compute daily MAE on common windows grouped by the first target's AEST date."""
    common_origins = sorted(
        origin for origin in actuals
        if all(origin in forecast for forecast in forecasts.values())
    )
    by_day = defaultdict(list)
    for origin in common_origins:
        day = datetime.fromtimestamp(target_slots(origin)[0], AEST).date().isoformat()
        by_day[day].append(origin)

    daily = []
    for day in sorted(by_day):
        origins = by_day[day]
        day_actuals = {origin: actuals[origin] for origin in origins}
        day_scores = {
            name: score_mae({origin: forecast[origin] for origin in origins}, day_actuals)
            for name, forecast in forecasts.items()
        }
        aemo_mae = day_scores["AEMO"]["overall_mae"]
        daily.append({
            "date": day,
            "windows": len(origins),
            "first_target": _aest(target_slots(origins[0])[0]),
            "last_target": _aest(target_slots(origins[-1])[-1]),
            "mae": {name: day_scores[name]["overall_mae"] for name in forecasts},
            "improvement_vs_aemo_pct": {
                name: 100.0 * (aemo_mae - day_scores[name]["overall_mae"]) / aemo_mae
                for name in forecasts
            },
        })
    return daily


def _load_worker_report(path, worker_name, *, reuse=False):
    if not reuse or not path.exists():
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", worker_name],
            check=True,
        )
    payload = json.loads(path.read_text())
    forecasts = {
        model: {int(origin): tuple(values) for origin, values in series.items()}
        for model, series in payload["forecasts"].items()
    }
    return payload["report"], forecasts


def _check_refit_matches_feature_set_c():
    """Verify refit Feature Set C rows match the earlier November validation dataset exactly."""
    with closing(open_dataset(TEST_DATASET_DB)) as test_db, closing(open_dataset(SUPPLY_DATASET_DB)) as val_db:
        test_rows = test_db.execute(
            "SELECT prediction_at, price_current, demand_current, available_generation_current, y_05m, y_60m "
            "FROM windows WHERE split = 'train' AND prediction_at >= ? ORDER BY prediction_at",
            ("2026-11-01 00:00:00+10:00",),
        ).fetchall()
        val_rows = val_db.execute(
            "SELECT prediction_at, price_current, demand_current, available_generation_current, y_05m, y_60m "
            "FROM windows WHERE split = 'validation' AND prediction_at >= ? ORDER BY prediction_at",
            ("2026-11-01 00:00:00+10:00",),
        ).fetchall()
        if test_rows != val_rows:
            raise ValueError("Refit November Feature Set C rows diverge from feature_set_c.sqlite3")


def evaluate_test_period(*, reuse=False):
    """Run Task 11 independent test evaluation on 1–6 December 2026."""
    if not reuse or not DECEMBER_SUPPLY_DB.exists():
        supply_report = build_december_supply_source()
    else:
        with closing(open_cleaned(DECEMBER_SUPPLY_DB)) as connection:
            supply_report = json.loads(connection.execute("SELECT report FROM source_report").fetchone()[0])

    if not reuse or not TEST_DATASET_DB.exists():
        dataset_report = build_test_feature_set_c()
    else:
        with closing(open_dataset(TEST_DATASET_DB)) as dataset:
            dataset_report = json.loads(dataset.execute("SELECT report FROM dataset_report").fetchone()[0])

    _check_refit_matches_feature_set_c()

    with closing(open_dataset(TEST_DATASET_DB)) as dataset:
        test_inputs, test_actuals = load_test_xy(dataset)
        excluded_inputs = dataset.execute("""
            SELECT prediction_at, missing_features FROM unavailable_inputs
            WHERE split = 'test' AND complete_target_window = 1
            ORDER BY prediction_at
        """).fetchall()

    xgb_report, xgb_forecasts = _load_worker_report(XGBOOST_TEST_REPORT, "xgboost", reuse=reuse)
    chronos_report, chronos_forecasts = _load_worker_report(CHRONOS_TEST_REPORT, "chronos", reuse=reuse)

    started = perf_counter()
    persistence_forecasts = predict_persistence(test_inputs)
    persistence_seconds = perf_counter() - started

    with closing(open_cleaned(CLEAN_DB)) as cleaned:
        aligned = align_forecasts(chronos_forecasts["Chronos-2 C"], load_test_aemo(cleaned), test_actuals)

    forecasts = {
        "Chronos-2 C": chronos_forecasts["Chronos-2 C"],
        "XGBoost C": xgb_forecasts["XGBoost C"],
        "Persistence": persistence_forecasts,
        "AEMO": aligned["benchmark"],
    }
    scores = compare_forecasts(forecasts, test_actuals)
    improvements = improvement_over_aemo(scores)
    daily = score_daily_mae(forecasts, test_actuals)

    offsets = [issued - origin for origin, issued in aligned["issue_times"].items()]
    first_origin = min(test_actuals)
    last_origin = max(test_actuals)
    report = {
        "period": {
            "test_start_target": _aest(target_slots(first_origin)[0]),
            "test_end_target": _aest(target_slots(last_origin)[-1]),
            "first_origin": _aest(first_origin),
            "last_origin": _aest(last_origin),
            "eligible_test_windows": len(test_actuals),
            "common_windows": scores["AEMO"]["windows"],
            "days": len(daily),
        },
        "model_configs": {
            "XGBoost C": {
                "feature_set": "C (31 features: price, time, demand, supply)",
                "history_days": HISTORY_DAYS,
                "training_start": REFIT_TRAIN_START,
                "training_cutoff": TEST_TRAINING_CUTOFF,
                "hyperparameters": dict(XGBOOST_PARAMS),
                "objective": "reg:absoluteerror",
                "retraining_during_test": False,
            },
            "Chronos-2 C": {
                "feature_set": "C (price target + 6 past-only covariates: demand and 5 supply series)",
                "checkpoint": CHECKPOINT,
                "revision": REVISION,
                "context_slots": CONTEXT_SLOTS,
                "context_days": CONTEXT_SLOTS * INTERVAL // 86400,
                "frozen_weights": True,
                "cross_learning": False,
                "retraining_during_test": False,
            },
        },
        "december_supply": supply_report,
        "dataset": dataset_report,
        "coverage": {
            name: len(forecast.keys() & test_actuals.keys())
            for name, forecast in forecasts.items()
        },
        "excluded_test": [
            {"prediction_at": cutoff, "reason": f"Unavailable inputs: {features}"}
            for cutoff, features in excluded_inputs
        ] + [
            {"prediction_at": _aest(origin), "reason": reason}
            for origin, reason in aligned["unmatched"].items() if origin in test_actuals
        ],
        "scores": scores,
        "improvement_vs_aemo_pct": improvements,
        "daily": daily,
        "runtime": {
            "Chronos-2 C": chronos_report["Chronos-2 C"],
            "XGBoost C": xgb_report["XGBoost C"],
            "Persistence": {"fit_seconds": None, "inference_seconds": persistence_seconds},
            "AEMO": {"fit_seconds": None, "inference_seconds": None},
        },
        "issue_time_comparison": {
            "model_nominal_cutoff": "Five-minute interval boundary origin (5 min before first target)",
            "model_availability_rule": (
                "Observations are eligible at origin only when settled (slot <= origin), "
                "not late-updated (LASTCHANGED - slot <= 300 s), and buffered (LASTCHANGED + 300 s <= origin)."
            ),
            "aemo_issue_offset_seconds": {
                "min": min(offsets),
                "median": median(offsets),
                "mean": round(fmean(offsets), 2),
                "max": max(offsets),
            },
            "fairness_implications": (
                f"AEMO P5MIN forecasts are issued {min(offsets)} to {max(offsets)} seconds "
                f"(median {median(offsets):.0f} s) after our models' nominal "
                "input cutoff, while our historical archive rule also enforces a 5-minute LASTCHANGED buffer "
                "(typically excluding the interval ending at origin because LASTCHANGED + 300 s falls ~3 s after "
                "origin). In addition, AEMO's predispatch engine accesses real-time SCADA, live generator offers, "
                "and network constraints. Consequently, this comparison is conservative against our models and "
                "favours AEMO; any MAE advantage achieved by our models is not an artefact of lookahead leakage."
            ),
        },
    }
    return report, forecasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("xgboost", "chronos"), help="Run one isolated model worker.")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing December test artifacts.")
    args = parser.parse_args()
    log = lambda message: print(message, file=sys.stderr, flush=True)
    if args.worker == "xgboost":
        report, forecasts = run_xgboost_test(log=log)
        write_worker_report(XGBOOST_TEST_REPORT, report, forecasts)
        print(XGBOOST_TEST_REPORT)
    elif args.worker == "chronos":
        report, forecasts = run_chronos_test(log=log)
        with NamedTemporaryFile(dir=CHRONOS_TEST_REPORT.parent, delete=False, mode="w") as output:
            json.dump({"report": report, "forecasts": forecasts}, output, allow_nan=False)
        Path(output.name).replace(CHRONOS_TEST_REPORT)
        print(CHRONOS_TEST_REPORT)
    else:
        report, _ = evaluate_test_period(reuse=args.reuse)
        write_worker_report(TEST_REPORT_PATH, report, {})
        print(TEST_REPORT_PATH)
