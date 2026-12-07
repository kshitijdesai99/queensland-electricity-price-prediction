"""Causal demand and supply ARIMAX forecasts for November validation."""

import json
import warnings
from contextlib import closing
from datetime import datetime
from time import perf_counter

import numpy as np

from aemo_arimax import HISTORY_DAYS, ORDER, _aest, fit_arimax, lagged_covariate, predict_arimax
from aemo_cleaning import open_cleaned
from aemo_dataset import VALIDATION_STOP
from aemo_demand import load_demand_history
from aemo_evaluation import score_mae
from aemo_features import DAY, HORIZON, HOUR, INTERVAL, TRAINING_STOP, load_price_history, price_grid, target_slots
from aemo_supply import SUPPLY_NAMES, load_supply_history


def run_arimax_supply_validation():
    """Return the November ARIMAX report and forecasts by origin for Feature Set C."""
    cutoff = int(datetime.fromisoformat(TRAINING_STOP).timestamp()) - INTERVAL
    stop = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    start = cutoff - HISTORY_DAYS * DAY + INTERVAL
    covariate_start = _aest(start - HOUR - DAY)
    covariate_stop = _aest(stop - HOUR)
    with closing(open_cleaned()) as connection:
        prices = load_price_history(connection, _aest(start), VALIDATION_STOP)
        demand = load_demand_history(connection, covariate_start, covariate_stop)
    supply = load_supply_history(covariate_start, covariate_stop)
    histories = {"TOTALDEMAND": demand} | {name: supply[name] for name in SUPPLY_NAMES}

    origins = range(cutoff, stop - HORIZON * INTERVAL, INTERVAL)
    actuals = {
        origin: tuple(prices[slot][0] for slot in target_slots(origin))
        for origin in origins
        if all(slot in prices for slot in target_slots(origin))
    }
    values, ready = price_grid(prices, start, origins[-1])
    count = HISTORY_DAYS * DAY // INTERVAL
    training = np.where(ready[:count] <= cutoff, values[:count], np.nan)
    columns = []
    for name, history in histories.items():
        column = lagged_covariate(history, start, stop - INTERVAL)
        if not np.isfinite(column).all():
            raise ValueError(f"ARIMAX could not build a finite lagged covariate for {name}")
        columns.append(column)
    covariates = np.column_stack(columns)
    center = covariates[:count].mean(axis=0)
    scale = covariates[:count].std(axis=0)
    if np.any(scale == 0):
        constant = ", ".join(name for name, deviation in zip(histories, scale, strict=True) if deviation == 0)
        raise ValueError(f"ARIMAX needs training variation in {constant}")
    scaled = (covariates - center) / scale

    started = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        fitted = fit_arimax(training, scaled[:count])
    fit_seconds = perf_counter() - started
    started = perf_counter()
    predictions = predict_arimax(fitted, values, ready, start, actuals, scaled)
    inference_seconds = perf_counter() - started
    coefficient_names = (*histories, *fitted.param_names[len(histories):])
    report = {
        "order": list(ORDER),
        "history_days": HISTORY_DAYS,
        "training_start": _aest(start),
        "training_cutoff": _aest(cutoff),
        "training_slots": count,
        "training_missing": int(np.isnan(training).sum()),
        "demand_covariate": "Latest eligible TOTALDEMAND as of target minus 60 minutes",
        "demand_training_mean_mw": float(center[0]),
        "demand_training_std_mw": float(scale[0]),
        "demand_coefficient_scaled": float(fitted.params[0]),
        "demand_coefficient_per_mw": float(fitted.params[0] / scale[0]),
        "covariate_timing": "Latest eligible observation as of target minus 60 minutes",
        "covariates": {
            name: {
                "training_mean_mw": float(mean),
                "training_std_mw": float(deviation),
                "coefficient_scaled": float(coefficient),
                "coefficient_per_mw": float(coefficient / deviation),
            }
            for name, mean, deviation, coefficient in zip(
                histories, center, scale, fitted.params[:len(histories)], strict=True,
            )
        },
        "coefficients": dict(zip(coefficient_names, map(float, fitted.params), strict=True)),
        "converged": bool(fitted.mle_retvals["converged"]),
        "warnings": list(dict.fromkeys(str(item.message) for item in captured)),
        "fit_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "forecast_windows": len(predictions),
        "arimax_validation": score_mae(predictions, actuals),
    }
    return report, predictions


if __name__ == "__main__":
    print(json.dumps(run_arimax_supply_validation()[0], indent=2))
