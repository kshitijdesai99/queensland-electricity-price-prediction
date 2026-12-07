"""Select and score twelve direct XGBoost forecasts on November validation."""

import json
from contextlib import closing
from datetime import datetime
from time import perf_counter

import numpy as np
import xgboost as xgb

from aemo_arima import run_arima_validation
from aemo_baseline import load_validation_aemo, load_validation_xy, predict_persistence
from aemo_cleaning import open_cleaned
from aemo_dataset import iter_prepared_xy, open_dataset, prepared_feature_names
from aemo_evaluation import align_forecasts, compare_forecasts, score_mae
from aemo_features import AEST, DAY, HORIZON, INTERVAL, TRAINING_START, TRAINING_STOP


HISTORY_DAYS = (90, 365, None)
BASE_PARAMS = {"max_depth": 4, "n_estimators": 160, "learning_rate": 0.10, "min_child_weight": 20}
PARAM_VARIANTS = {"max_depth": 6, "n_estimators": 320, "learning_rate": 0.05, "min_child_weight": 5}
THREADS = 4


def fit_xgboost(x_train, y_train, settings, *, feature_names=None):
    """Fit one independent absolute-error tree ensemble per target horizon."""
    if y_train.shape != (len(x_train), HORIZON):
        raise ValueError(f"Expected one row of {HORIZON} targets for each training input")
    x = xgb.QuantileDMatrix(x_train, feature_names=feature_names, nthread=THREADS)
    parameters = {
        **settings, "objective": "reg:absoluteerror", "tree_method": "hist",
        "seed": 0, "nthread": THREADS,
    }
    rounds = parameters.pop("n_estimators")
    models = []
    # The horizon labels change, while the quantized feature matrix is shared.
    for targets in y_train.T:
        x.set_label(targets)
        models.append(xgb.train(parameters, x, num_boost_round=rounds))
    return models


def predict_xgboost(models, origins, x):
    matrix = np.column_stack([model.inplace_predict(x) for model in models])
    if not np.isfinite(matrix).all():
        raise ValueError("XGBoost produced a nonfinite forecast")
    return dict(zip(origins, map(tuple, matrix.tolist()), strict=True))


def xgboost_importance(models, feature_names):
    """Report each feature's fraction of total split gain for every horizon."""
    result = []
    for step, model in enumerate(models, 1):
        gains = model.get_score(importance_type="total_gain")
        total = sum(gains.values())
        result.append({
            "horizon_minutes": step * INTERVAL // 60,
            **{name: gains.get(name, 0.0) / total if total else 0.0 for name in feature_names},
        })
    return result


def _run_trial(training, feature_names, origins, x_validation, actuals, days, settings, stage):
    stop = int(datetime.fromisoformat(TRAINING_STOP).timestamp())
    start = stop - days * DAY if days else int(datetime.fromisoformat(TRAINING_START).timestamp())
    first = np.searchsorted(training["origin"], start - INTERVAL)
    values = training["xy"][first:]
    width = len(feature_names)
    started = perf_counter()
    models = fit_xgboost(values[:, :width], values[:, width:], settings, feature_names=list(feature_names))
    fit_seconds = perf_counter() - started
    started = perf_counter()
    predictions = predict_xgboost(models, origins, x_validation)
    inference_seconds = perf_counter() - started
    score = score_mae(predictions, actuals)
    return {
        "stage": stage,
        "history_days": days,
        "history_start": datetime.fromtimestamp(start, AEST).date().isoformat(),
        "training_windows": len(values),
        **settings,
        "fit_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "validation_mae": score["overall_mae"],
        "forecast_windows": score["windows"],
    }, models, predictions, score


def evaluate_xgboost_validation():
    """Return the XGBoost notebook and CLI report."""
    report, _ = run_xgboost_validation()
    return report


def run_xgboost_validation():
    """Select history, tune on that history, then score the shared November sample."""
    with closing(open_dataset()) as dataset:
        feature_names = prepared_feature_names(dataset)
        rows = iter_prepared_xy(dataset, feature_names, "train", TRAINING_START, TRAINING_STOP)
        row_type = np.dtype([("origin", np.int64), ("xy", np.float32, len(feature_names) + HORIZON)])
        training = np.fromiter(((origin, values) for origin, *values in rows), dtype=row_type)
        inputs, actuals = load_validation_xy(dataset)
    origins = tuple(inputs)
    x_validation = np.array(
        [[features[name] for name in feature_names] for features in inputs.values()], dtype=np.float32
    )

    trials = []
    history_winner = None
    for days in HISTORY_DAYS:
        candidate = _run_trial(
            training, feature_names, origins, x_validation, actuals, days, BASE_PARAMS, "History"
        )
        trials.append(candidate[0])
        if history_winner is None or candidate[0]["validation_mae"] < history_winner[0]["validation_mae"]:
            history_winner = candidate

    best = history_winner
    days = history_winner[0]["history_days"]
    for parameter, value in PARAM_VARIANTS.items():
        candidate = _run_trial(
            training, feature_names, origins, x_validation, actuals, days,
            {**BASE_PARAMS, parameter: value}, "Tuning",
        )
        trials.append(candidate[0])
        if candidate[0]["validation_mae"] < best[0]["validation_mae"]:
            best = candidate

    selected, models, predictions, validation_score = best
    arima_report, arima, all_actuals = run_arima_validation()
    started = perf_counter()
    persistence = predict_persistence(inputs)
    persistence_seconds = perf_counter() - started
    with closing(open_cleaned()) as cleaned:
        paired = align_forecasts(arima, load_validation_aemo(cleaned), all_actuals)
    forecasts = {"XGBoost": predictions, "ARIMA": arima, "Persistence": persistence, "AEMO": paired["benchmark"]}
    report = {
        "version": xgb.__version__,
        "threads": THREADS,
        "trials": trials,
        "history_winner": history_winner[0],
        "selected": selected,
        "xgboost_validation": validation_score,
        "validation_windows": len(all_actuals),
        "coverage": {name: sum(origin in all_actuals for origin in forecasts[name]) for name in forecasts},
        "timing": {
            "XGBoost": [selected["fit_seconds"], selected["inference_seconds"]],
            "ARIMA": [arima_report["selected"]["fit_seconds"], arima_report["selected"]["inference_seconds"]],
            "Persistence": [None, persistence_seconds],
            "AEMO": [None, None],
        },
        "comparison": compare_forecasts(forecasts, actuals),
        "feature_importance": xgboost_importance(models, feature_names),
        "unavailable_inputs": arima_report["persistence_unavailable"],
        "unmatched_aemo": [
            {
                "prediction_at": datetime.fromtimestamp(origin, AEST).isoformat(sep=" "),
                "reason": reason,
            }
            for origin, reason in paired["unmatched"].items()
            if origin in all_actuals
        ],
    }
    return report, forecasts


if __name__ == "__main__":
    print(json.dumps(evaluate_xgboost_validation(), indent=2))
