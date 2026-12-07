"""Price-only ARIMA selection and fixed-parameter validation forecasts."""

import json
import warnings
from contextlib import closing
from datetime import datetime
from time import perf_counter

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from aemo_baseline import load_validation_aemo, load_validation_xy, predict_persistence
from aemo_cleaning import open_cleaned
from aemo_dataset import VALIDATION_STOP, open_dataset
from aemo_evaluation import align_forecasts, score_mae
from aemo_features import (
    AEST, BUFFER, DAY, HORIZON, INTERVAL, LATE_UPDATE_LIMIT, TRAINING_STOP,
    load_price_history, price_grid, target_slots,
)


HISTORY_DAYS = (7, 30, 90)
ORDERS = ((1, 0, 0), (1, 1, 0), (1, 1, 1))
MAX_DELAY_SLOTS = (BUFFER + LATE_UPDATE_LIMIT + INTERVAL - 1) // INTERVAL


def fit_arima(prices, order):
    """Fit a nonseasonal ARIMA in state-space form, retaining missing slots."""
    trend = "n" if order[1] else "c"
    return SARIMAX(np.asarray(prices).reshape(-1, 1), order=order, trend=trend).fit(
        method="lbfgs", maxiter=100, disp=False, cov_type="none"
    )


def predict_arima(fitted, values, ready_at, start, origins):
    """Forecast each cutoff with fixed parameters and only as-of observations."""
    origins = np.asarray(tuple(origins), dtype=np.int64)
    offsets = origins - start
    indices = offsets // INTERVAL
    if np.any(offsets % INTERVAL) or np.any(indices < MAX_DELAY_SLOTS) or np.any(indices >= len(values)):
        raise ValueError("Forecast cutoffs must lie on the five-minute grid with enough history")

    # An input that is ever eligible arrives at most BUFFER + LATE_UPDATE_LIMIT
    # seconds after settlement. The prefix is therefore final before the last
    # MAX_DELAY_SLOTS slots. Refilter those recent slots as of each cutoff.
    states = fitted.model.clone(values[:, None]).filter(fitted.params, cov_type="none").filter_results
    recent_start = indices - MAX_DELAY_SLOTS + 1
    mean = states.predicted_state[:, recent_start].T.copy()
    covariance = states.predicted_state_cov[:, :, recent_start].transpose(2, 0, 1).copy()
    design = states.design[0, :, 0]
    observation_intercept = states.obs_intercept[0, 0]
    observation_variance = states.obs_cov[0, 0, 0]
    transition = states.transition[:, :, 0]
    state_intercept = states.state_intercept[:, 0]
    selection = states.selection[:, :, 0]
    process_noise = selection @ states.state_cov[:, :, 0] @ selection.T

    for step in range(MAX_DELAY_SLOTS):
        slot = recent_start + step
        observed = ready_at[slot] <= origins
        innovations = values[slot[observed]] - observation_intercept - mean[observed] @ design
        projected = covariance[observed] @ design
        gain = projected / (projected @ design + observation_variance)[:, None]
        mean[observed] += gain * innovations[:, None]
        covariance[observed] -= gain[:, :, None] * projected[:, None, :]
        mean = mean @ transition.T + state_intercept
        covariance = transition @ covariance @ transition.T + process_noise

    forecasts = []
    for _ in range(HORIZON):
        forecasts.append(observation_intercept + mean @ design)
        mean = mean @ transition.T + state_intercept
    matrix = np.column_stack(forecasts)
    if not np.isfinite(matrix).all():
        raise ValueError("ARIMA produced a nonfinite forecast")
    return {int(origin): tuple(row) for origin, row in zip(origins, matrix, strict=True)}


def _aest(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


def evaluate_arima_validation():
    """Return the ARIMA notebook and CLI report."""
    report, _, _ = run_arima_validation()
    return report


def run_arima_validation():
    """Select converged ARIMA fits on November MAE and score the common sample."""
    cutoff = int(datetime.fromisoformat(TRAINING_STOP).timestamp()) - INTERVAL
    validation_stop = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    origins = np.arange(cutoff, validation_stop - HORIZON * INTERVAL, INTERVAL)
    first = cutoff - max(HISTORY_DAYS) * DAY + INTERVAL
    with closing(open_cleaned()) as cleaned:
        prices = load_price_history(cleaned, _aest(first), VALIDATION_STOP)
        benchmark_rows = list(load_validation_aemo(cleaned))
    validation_actuals = {
        int(origin): tuple(prices[slot][0] for slot in target_slots(int(origin)))
        for origin in origins
        if all(slot in prices for slot in target_slots(int(origin)))
    }

    trials, best, best_predictions = [], None, None
    for days in HISTORY_DAYS:
        start = cutoff - days * DAY + INTERVAL
        values, ready = price_grid(prices, start, int(origins[-1]))
        count = days * DAY // INTERVAL
        training = np.where(ready[:count] <= cutoff, values[:count], np.nan)
        for order in ORDERS:
            trial = {
                "history_days": days,
                "order": list(order),
                "training_start": _aest(start),
                "training_slots": count,
                "training_missing": int(np.isnan(training).sum()),
            }
            started = perf_counter()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                try:
                    fitted = fit_arima(training, order)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                    trial["error"] = str(error)
                    fitted = None
            trial["fit_seconds"] = perf_counter() - started
            trial["warnings"] = list(dict.fromkeys(str(item.message) for item in captured))
            trial["converged"] = fitted is not None and bool(fitted.mle_retvals["converged"])
            trials.append(trial)
            if fitted is None:
                continue
            started = perf_counter()
            try:
                predictions = predict_arima(fitted, values, ready, start, origins)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                trial["error"] = str(error)
                continue
            trial["inference_seconds"] = perf_counter() - started
            trial["forecast_windows"] = len(predictions)
            trial["validation_mae"] = score_mae(
                {origin: predictions[origin] for origin in validation_actuals}, validation_actuals
            )["overall_mae"]
            if trial["converged"] and (best is None or trial["validation_mae"] < best["validation_mae"]):
                best, best_predictions = trial, predictions
    if best is None:
        raise RuntimeError(f"No converged ARIMA configuration produced validation forecasts: {trials}")

    with closing(open_dataset()) as dataset:
        inputs, prepared_actuals = load_validation_xy(dataset)
    persistence = predict_persistence(inputs)
    arima_on_prepared = {origin: best_predictions[origin] for origin in persistence}
    paired = align_forecasts(arima_on_prepared, benchmark_rows, prepared_actuals)
    common = paired["actuals"]
    report = {
        "training_cutoff": _aest(cutoff),
        "trials": trials,
        "selected": best,
        "arima_validation": score_mae(
            {origin: best_predictions[origin] for origin in validation_actuals}, validation_actuals
        ),
        "validation_origins": len(origins),
        "persistence_windows": len(persistence),
        "comparison": {
            "ARIMA": score_mae(paired["model"], common),
            "Persistence": score_mae({origin: persistence[origin] for origin in common}, common),
            "AEMO": score_mae(paired["benchmark"], common),
        },
        "unmatched_aemo": [
            {
                "prediction_at": _aest(origin),
                "target_start": _aest(target_slots(origin)[0]),
                "reason": reason,
            }
            for origin, reason in paired["unmatched"].items()
        ],
        "persistence_unavailable": [_aest(origin) for origin in validation_actuals if origin not in persistence],
    }
    return report, best_predictions, validation_actuals


if __name__ == "__main__":
    print(json.dumps(evaluate_arima_validation(), indent=2))
