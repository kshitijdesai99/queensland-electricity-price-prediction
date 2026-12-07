"""Build Feature Set B and compare demand experiments on common November windows."""

import argparse
import json
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from time import perf_counter

from aemo_arima import run_arima_validation
from aemo_arimax import run_arimax_validation
from aemo_baseline import load_validation_aemo, load_validation_xy, predict_persistence
from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import DATASET_DB, TARGETS, open_dataset
from aemo_demand import DEMAND_DATASET_DB, build_demand_dataset
from aemo_evaluation import align_forecasts, compare_forecasts
from aemo_feature_b_tabular import WORKER_REPORTS, write_worker_report
from aemo_features import AEST, FEATURES


REPORT_PATH = DATASET_DB.with_name("feature_b_validation.json")
CHRONOS_REPORT = DATASET_DB.with_name("feature_b_chronos.json")
MODEL_PAIRS = (
    ("Persistence", "Persistence", "Persistence"),
    ("ARIMA / ARIMAX", "ARIMA", "ARIMAX"),
    ("XGBoost", "XGBoost A", "XGBoost B"),
    ("TabPFN", "TabPFN A", "TabPFN B"),
    ("Chronos-2", "Chronos-2 A", "Chronos-2 B"),
    ("AEMO", "AEMO", "AEMO"),
)


def _check_a_subset(dataset):
    """Validate shared price features and actual targets against Feature Set A."""
    check_prepared_subset(dataset, DATASET_DB, FEATURES)


def check_prepared_subset(dataset, reference, feature_names):
    """Require each retained row and its shared features and targets to match."""
    dataset.execute("ATTACH DATABASE ? AS reference", (f"{reference.as_uri()}?mode=ro",))
    columns = (*feature_names, *TARGETS)
    changed = " OR ".join(f'a."{name}" IS NOT b."{name}"' for name in columns)
    mismatch = dataset.execute(f"""
        SELECT b.prediction_at
        FROM windows b LEFT JOIN reference.windows a ON a.prediction_at = b.prediction_at
        WHERE b.split IN ('train', 'validation')
          AND (a.split IS NOT b.split OR {changed})
        LIMIT 1
    """).fetchone()
    dataset.execute("DETACH DATABASE reference")
    if mismatch is not None:
        raise ValueError(f"Prepared row differs from {reference.name} at {mismatch[0]}")


def _fresh(path, *sources):
    return path.exists() and path.stat().st_mtime_ns >= max(source.stat().st_mtime_ns for source in sources)


def _worker_result(path, command, sources, *, reuse):
    if not reuse or not _fresh(path, *sources):
        subprocess.run([sys.executable, *command], cwd=Path(__file__).resolve().parent, check=True)
    result = json.loads(path.read_text())
    forecasts = {
        name: {int(origin): values for origin, values in forecast.items()}
        for name, forecast in result["forecasts"].items()
    }
    return result["report"], forecasts


def _format_time(origin):
    return datetime.fromtimestamp(origin, AEST).isoformat(sep=" ")


def evaluate_feature_b(*, reuse=False):
    """Replay selected models, and score the arithmetically identical target windows."""
    if not reuse or not _fresh(DEMAND_DATASET_DB, CLEAN_DB):
        build_demand_dataset()
    with closing(open_dataset(DEMAND_DATASET_DB)) as dataset:
        _check_a_subset(dataset)
        dataset_report = json.loads(dataset.execute("SELECT report FROM dataset_report").fetchone()[0])
        excluded = dict(dataset.execute("""
            SELECT prediction_at, missing_features FROM unavailable_inputs
            WHERE split = 'validation' AND complete_target_window = 1
            ORDER BY prediction_at
        """))
        _, demand_actuals = load_validation_xy(dataset)
    with closing(open_dataset()) as dataset:
        inputs_a, price_actuals = load_validation_xy(dataset)
        train_a = dataset.execute("SELECT COUNT(*) FROM windows WHERE split = 'train'").fetchone()[0]

    runtime = {}
    forecasts = {}
    for name, path in WORKER_REPORTS.items():
        details, predictions = _worker_result(
            path, ["aemo_feature_b_tabular.py", name],
            (DEMAND_DATASET_DB, DATASET_DB), reuse=reuse,
        )
        runtime.update(details)
        forecasts.update(predictions)
    details, predictions = _worker_result(
        CHRONOS_REPORT, ["aemo_chronos_demand.py"], (CLEAN_DB,), reuse=reuse,
    )
    runtime.update(details)
    forecasts.update(predictions)

    arima_report, arima, actuals = run_arima_validation()
    arimax_report, arimax = run_arimax_validation()
    runtime.update({"ARIMA": arima_report["selected"], "ARIMAX": arimax_report})
    now = perf_counter()
    forecasts["Persistence"] = predict_persistence(inputs_a)
    runtime["Persistence"] = {"inference_seconds": perf_counter() - now}
    forecasts.update(ARIMA=arima, ARIMAX=arimax)
    with closing(open_cleaned()) as cleaned:
        aligned = align_forecasts(arima, load_validation_aemo(cleaned), actuals)
    forecasts["AEMO"] = aligned["benchmark"]

    scores = compare_forecasts(forecasts, demand_actuals)
    expected_common = demand_actuals.keys() & aligned["actuals"].keys()
    if any(not expected_common <= forecast.keys() for forecast in forecasts.values()):
        raise ValueError("One or more models did not cover the expected common validation windows")
    rows = []
    for name, a, b in MODEL_PAIRS:
        before, after = scores[a]["overall_mae"], scores[b]["overall_mae"]
        rows.append({
            "model": name, "model_a": a, "model_b": b, "mae_a": before, "mae_b": after,
            "improvement_pct": 100 * (before - after) / before,
        })
    return {
        "dataset": dataset_report,
        "price_only_rows": {"train": train_a, "validation": len(price_actuals)},
        "validation_windows": len(actuals),
        "common_windows": len(expected_common),
        "coverage": {name: len(forecast.keys() & actuals.keys()) for name, forecast in forecasts.items()},
        "excluded_validation": [
            {"prediction_at": cutoff, "reason": f"Unavailable inputs: {features}"}
            for cutoff, features in excluded.items()
        ] + [
            {"prediction_at": _format_time(origin), "reason": reason}
            for origin, reason in aligned["unmatched"].items() if origin in actuals
        ],
        "comparison": rows,
        "scores": scores,
        "runtime": runtime,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse model outputs from the same data snapshot.")
    report = evaluate_feature_b(reuse=parser.parse_args().reuse)
    write_worker_report(REPORT_PATH, report, {})
    print(REPORT_PATH)
