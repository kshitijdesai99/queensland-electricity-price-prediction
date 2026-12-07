"""Build Feature Set C and compare feature sets on the same November forecast windows."""

import argparse
import json
from contextlib import closing
from time import perf_counter

from aemo_arima import run_arima_validation
from aemo_arimax import run_arimax_validation
from aemo_baseline import load_validation_aemo, load_validation_xy, predict_persistence
from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import DATASET_DB, open_dataset
from aemo_demand import DEMAND_DATASET_DB, FEATURE_SET_B_COLUMNS, build_demand_dataset
from aemo_evaluation import align_forecasts, compare_forecasts
from aemo_feature_b import CHRONOS_REPORT as DEMAND_CHRONOS_REPORT
from aemo_feature_b import _format_time, _fresh, _worker_result, check_prepared_subset
from aemo_feature_b_tabular import SUPPLY_WORKER_REPORTS, WORKER_REPORTS, write_worker_report


REPORT_PATH = DATASET_DB.with_name("feature_c_validation.json")
CHRONOS_REPORT = DATASET_DB.with_name("feature_c_chronos.json")
MODEL_VARIANTS = {
    "Persistence": ("Persistence",) * 3,
    "ARIMA / ARIMAX": ("ARIMA", "ARIMAX", "ARIMAX C"),
    "XGBoost": ("XGBoost A", "XGBoost B", "XGBoost C"),
    "TabPFN": ("TabPFN A", "TabPFN B", "TabPFN C"),
    "Chronos-2": ("Chronos-2 A", "Chronos-2 B", "Chronos-2 C"),
    "AEMO": ("AEMO",) * 3,
}


def _split_counts(path):
    with closing(open_dataset(path)) as dataset:
        return dict(dataset.execute("""
            SELECT split, count(*) FROM windows
            WHERE split IN ('train', 'validation') GROUP BY split
        """))


def evaluate_feature_c(*, reuse=False):
    """Keep the earlier settings and evaluate every version on their shared cutoffs."""
    from aemo_arimax_supply import run_arimax_supply_validation
    from aemo_supply import SUPPLY_DATASET_DB, SUPPLY_SOURCE_DB, build_supply_dataset

    if not _fresh(DEMAND_DATASET_DB, CLEAN_DB):
        build_demand_dataset()
    if (
        not reuse
        or not SUPPLY_SOURCE_DB.exists()
        or not _fresh(SUPPLY_DATASET_DB, CLEAN_DB, DEMAND_DATASET_DB, SUPPLY_SOURCE_DB)
    ):
        build_supply_dataset()
    with closing(open_dataset(SUPPLY_DATASET_DB)) as dataset:
        check_prepared_subset(dataset, DEMAND_DATASET_DB, tuple(FEATURE_SET_B_COLUMNS))
        dataset_report = json.loads(dataset.execute("SELECT report FROM dataset_report").fetchone()[0])
        excluded_inputs = dataset.execute("""
            SELECT prediction_at, missing_features FROM unavailable_inputs
            WHERE split = 'validation' AND complete_target_window = 1
            ORDER BY prediction_at
        """).fetchall()
        _, supply_actuals = load_validation_xy(dataset)
    with closing(open_dataset()) as dataset:
        inputs_a, _ = load_validation_xy(dataset)

    runtime = {}
    forecasts = {}

    def collect(path, command, sources, *, reuse_worker):
        detail, predictions = _worker_result(path, command, sources, reuse=reuse_worker)
        runtime.update(detail)
        forecasts.update(predictions)

    for model, path in WORKER_REPORTS.items():
        collect(path, ["aemo_feature_b_tabular.py", model], (DEMAND_DATASET_DB, DATASET_DB), reuse_worker=True)
        collect(
            SUPPLY_WORKER_REPORTS[model], ["aemo_feature_b_tabular.py", model, "--feature-set", "C"],
            (SUPPLY_DATASET_DB,), reuse_worker=reuse,
        )
    collect(DEMAND_CHRONOS_REPORT, ["aemo_chronos_demand.py"], (CLEAN_DB,), reuse_worker=True)
    collect(CHRONOS_REPORT, ["aemo_chronos_supply.py"], (CLEAN_DB, SUPPLY_SOURCE_DB), reuse_worker=reuse)

    arima_report, arima, actuals = run_arima_validation()
    arimax_report, arimax = run_arimax_validation()
    supply_report, arimax_c = run_arimax_supply_validation()
    runtime.update({"ARIMA": arima_report["selected"], "ARIMAX": arimax_report, "ARIMAX C": supply_report})
    started = perf_counter()
    forecasts["Persistence"] = predict_persistence(inputs_a)
    runtime["Persistence"] = {"inference_seconds": perf_counter() - started}
    forecasts.update({"ARIMA": arima, "ARIMAX": arimax, "ARIMAX C": arimax_c})
    with closing(open_cleaned()) as cleaned:
        aligned = align_forecasts(arima, load_validation_aemo(cleaned), actuals)
    forecasts["AEMO"] = aligned["benchmark"]

    scores = compare_forecasts(forecasts, supply_actuals)
    eligible_windows = supply_actuals.keys() & aligned["actuals"].keys()
    additional_exclusions = []
    for origin in sorted(eligible_windows):
        missing_forecasts = [name for name, forecast in forecasts.items() if origin not in forecast]
        if missing_forecasts:
            additional_exclusions.append({
                "prediction_at": _format_time(origin),
                "reason": f"Missing forecasts: {', '.join(missing_forecasts)}",
            })
    comparison = []
    for model, versions in MODEL_VARIANTS.items():
        a, b, c = [scores[name]["overall_mae"] for name in versions]
        comparison.append({
            "model": model, "versions": list(versions), "mae_a": a, "mae_b": b, "mae_c": c,
            "improvement_ab_pct": 100 * (a - b) / a,
            "improvement_bc_pct": 100 * (b - c) / b,
            "improvement_ac_pct": 100 * (a - c) / a,
        })
    return {
        "dataset": dataset_report,
        "rows": {
            feature_set: _split_counts(path)
            for feature_set, path in (("A", DATASET_DB), ("B", DEMAND_DATASET_DB), ("C", SUPPLY_DATASET_DB))
        },
        "validation_windows": len(actuals),
        "common_windows": scores["AEMO"]["windows"],
        "coverage": {name: len(forecast.keys() & actuals.keys()) for name, forecast in forecasts.items()},
        "excluded_validation": [
            {"prediction_at": cutoff, "reason": f"Unavailable inputs: {features}"}
            for cutoff, features in excluded_inputs
        ] + [
            {"prediction_at": _format_time(origin), "reason": reason}
            for origin, reason in aligned["unmatched"].items() if origin in actuals
        ] + additional_exclusions,
        "comparison": comparison,
        "scores": scores,
        "runtime": runtime,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse Feature Set C outputs from the current data.")
    report = evaluate_feature_c(reuse=parser.parse_args().reuse)
    write_worker_report(REPORT_PATH, report, {})
    print(REPORT_PATH)
