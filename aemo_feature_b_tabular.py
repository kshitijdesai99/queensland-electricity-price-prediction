"""Run the selected XGBoost and TabPFN configurations for a feature set."""

import argparse
import json
import sys
from contextlib import closing
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from aemo_baseline import load_validation_xy
from aemo_dataset import DATASET_DB, iter_prepared_xy, open_dataset, prepared_feature_names
from aemo_demand import DEMAND_DATASET_DB, FEATURE_SET_B_COLUMNS
from aemo_features import AEST, FEATURES, TRAINING_STOP


XGBOOST_PARAMS = {"max_depth": 4, "n_estimators": 160, "learning_rate": 0.10, "min_child_weight": 5}
HISTORY_DAYS = 90
CONTEXT_ROWS = 10_000
WORKER_REPORTS = {
    model: DATASET_DB.with_name(f"feature_b_{model}.json") for model in ("xgboost", "tabpfn")
}
SUPPLY_WORKER_REPORTS = {
    model: DATASET_DB.with_name(f"feature_c_{model}.json") for model in WORKER_REPORTS
}


def _load_data(dataset_path, expected_columns):
    train_stop = datetime.fromisoformat(TRAINING_STOP)
    train_start = (train_stop - timedelta(days=HISTORY_DAYS)).isoformat(sep=" ")
    with closing(open_dataset(dataset_path)) as dataset:
        names = prepared_feature_names(dataset)
        training = list(iter_prepared_xy(dataset, names, "train", train_start, TRAINING_STOP))
        inputs, _ = load_validation_xy(dataset)
    if names != tuple(expected_columns) or len(training) < CONTEXT_ROWS:
        raise ValueError("Expected the feature columns and at least 10,000 eligible training rows")

    values = np.array([row[1:] for row in training], dtype=np.float32)
    return names, training, values, inputs


def run_tabular_validation(model, log=print):
    """Estimate the effect of adding demand while holding fit examples fixed."""
    names, training, values, inputs_b = _load_data(DEMAND_DATASET_DB, FEATURE_SET_B_COLUMNS)
    with closing(open_dataset()) as dataset:
        inputs_a, _ = load_validation_xy(dataset)
    variants = (("A", FEATURES, inputs_a), ("B", names, inputs_b))
    return _run_variants(model, training, values, names, variants, log)


def run_supply_tabular_validation(model, log=print):
    """Use the full supply feature set with the selected model settings."""
    from aemo_supply import FEATURE_SET_C_COLUMNS, SUPPLY_DATASET_DB

    names, training, values, inputs = _load_data(SUPPLY_DATASET_DB, FEATURE_SET_C_COLUMNS)
    return _run_variants(model, training, values, names, (("C", names, inputs),), log)


def _run_variants(model, training, values, names, variants, log):
    width = len(names)
    if model == "xgboost":
        from aemo_xgboost import fit_xgboost, predict_xgboost, xgboost_importance
    else:
        from aemo_tabpfn import BATCH_SIZE, forecast_tabpfn_context, tabpfn_accelerator, tabpfn_context_fitter

        device, synchronize, sample_memory, clear_cache = tabpfn_accelerator()
        fitter, metadata = tabpfn_context_fitter(device)
        training, values = training[-CONTEXT_ROWS:], values[-CONTEXT_ROWS:]

    report, forecasts = {}, {}
    for feature_set, columns, inputs in variants:
        label = f"{'XGBoost' if model == 'xgboost' else 'TabPFN'} {feature_set}"
        origins = tuple(inputs)
        x_validation = np.array(
            [[row[name] for name in columns] for row in inputs.values()], dtype=np.float32,
        )
        x, y = values[:, :len(columns)], values[:, width:]
        details = {
            "training_windows": len(values),
            "first_training_origin": datetime.fromtimestamp(training[0][0], AEST).isoformat(sep=" "),
            "last_training_origin": datetime.fromtimestamp(training[-1][0], AEST).isoformat(sep=" "),
        }
        log(f"{label} · {len(x):,} training windows and {len(origins):,} validation windows")
        if model == "xgboost":
            started = perf_counter()
            fitted = fit_xgboost(x, y, XGBOOST_PARAMS, feature_names=list(columns))
            fit_seconds = perf_counter() - started
            started = perf_counter()
            forecast = predict_xgboost(fitted, origins, x_validation)
            inference_seconds = perf_counter() - started
            details.update(settings=XGBOOST_PARAMS, importance=xgboost_importance(fitted, columns))
        else:
            clear_cache()
            matrix, fit_seconds, inference_seconds, peak = forecast_tabpfn_context(
                x, y, x_validation, fitter, synchronize, sample_memory, lambda message: log(f"{label} · {message}"),
            )
            forecast = dict(zip(origins, map(tuple, matrix.tolist()), strict=True))
            details.update(
                **metadata, version=version("tabpfn"), device=device, batch_size=BATCH_SIZE,
                peak_accelerator_gib=peak,
            )
        report[label] = {**details, "fit_seconds": fit_seconds, "inference_seconds": inference_seconds}
        forecasts[label] = forecast
    return report, forecasts


def write_worker_report(path, report, forecasts):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as output:
        json.dump({"report": report, "forecasts": forecasts}, output)
    Path(output.name).replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=WORKER_REPORTS)
    parser.add_argument("--feature-set", choices=("B", "C"), default="B")
    args = parser.parse_args()
    run, paths = (
        (run_supply_tabular_validation, SUPPLY_WORKER_REPORTS) if args.feature_set == "C"
        else (run_tabular_validation, WORKER_REPORTS)
    )
    report, forecasts = run(args.model, log=lambda message: print(message, file=sys.stderr, flush=True))
    write_worker_report(paths[args.model], report, forecasts)
