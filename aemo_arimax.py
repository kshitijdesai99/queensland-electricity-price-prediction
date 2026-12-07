"""Causal demand-augmented ARIMA forecasts for November validation."""

import json
import warnings
from contextlib import closing
from datetime import datetime
from time import perf_counter

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from aemo_arima import predict_arima
from aemo_cleaning import open_cleaned
from aemo_dataset import VALIDATION_STOP
from aemo_demand import load_demand_history
from aemo_evaluation import score_mae
from aemo_features import (
    AEST, DAY, HORIZON, HOUR, INTERVAL, TRAINING_STOP, historical_price_availability,
    load_price_history, price_grid, target_slots,
)


ORDER = (1, 1, 1)
HISTORY_DAYS = 90


def lagged_covariate(history, start, end):
    """At each target, carry forward the latest value eligible one hour earlier."""
    eligible = historical_price_availability(history)
    events = iter(sorted((ready, slot) for slot, ready in eligible.items()))
    event = next(events, None)
    latest = None
    result = []
    for target in range(start, end + 1, INTERVAL):
        as_of = target - HOUR
        while event is not None and event[0] <= as_of:
            latest = event[1] if latest is None else max(latest, event[1])
            event = next(events, None)
        result.append(history[latest][0] if latest is not None else np.nan)
    return np.asarray(result, dtype=float)


def demand_covariate(demand, start, end):
    """At target t, use the latest eligible demand as of t minus one hour."""
    return lagged_covariate(demand, start, end)


def fit_arimax(prices, scaled_demand):
    """Estimate the covariate coefficients and ARIMA parameters jointly."""
    covariates = scaled_demand[:, None] if scaled_demand.ndim == 1 else scaled_demand
    model = SARIMAX(prices[:, None], exog=covariates, order=ORDER, trend="n")
    return model.fit(method="lbfgs", maxiter=100, disp=False, cov_type="none")


def predict_arimax(fitted, values, ready, start, origins, scaled_demand):
    """Use fixed coefficients and as-of price states at each origin."""
    origins = np.asarray(tuple(origins), dtype=np.int64)
    first_targets = (origins - start) // INTERVAL + 1
    required = max(len(values), int(first_targets.max(initial=0)) + HORIZON)
    if len(scaled_demand) < required:
        raise ValueError("The covariates must extend through the final forecast target")
    covariates = scaled_demand[:, None] if scaled_demand.ndim == 1 else scaled_demand
    covariate_count = fitted.model.k_exog
    if covariates.ndim != 2 or covariates.shape[1] != covariate_count:
        raise ValueError("The forecast covariates must match the fitted model")
    coefficients = fitted.params[:covariate_count]
    if covariate_count == 1:
        effect = coefficients[0] * covariates[:, 0]
        training_effect = coefficients[0] * fitted.model.exog[:, 0]
    else:
        effect = covariates @ coefficients
        training_effect = fitted.model.exog @ coefficients

    # SARIMAX models price minus the covariate effect as an ARIMA process. Reuse
    # the price-only as-of filter on that residual, then add the target effect.
    training_residuals = fitted.model.endog[:, 0] - training_effect
    residual_model = SARIMAX(training_residuals[:, None], order=ORDER, trend="n").filter(
        fitted.params[covariate_count:], cov_type="none"
    )
    residuals = values - effect[:len(values)]
    forecasts = predict_arima(residual_model, residuals, ready, start, origins)
    for origin, first_target in zip(origins, first_targets, strict=True):
        forecasts[int(origin)] = tuple(
            np.asarray(forecasts[int(origin)]) + effect[first_target:first_target + HORIZON]
        )
    if not np.isfinite(list(forecasts.values())).all():
        raise ValueError("ARIMAX produced a nonfinite forecast")
    return forecasts


def _aest(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


def run_arimax_validation():
    """Return model details, validation metrics, and forecasts by origin."""
    cutoff = int(datetime.fromisoformat(TRAINING_STOP).timestamp()) - INTERVAL
    stop = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    start = cutoff - HISTORY_DAYS * DAY + INTERVAL
    with closing(open_cleaned()) as connection:
        prices = load_price_history(connection, _aest(start), VALIDATION_STOP)
        demand = load_demand_history(connection, _aest(start - HOUR - DAY), VALIDATION_STOP)

    origins = range(cutoff, stop - HORIZON * INTERVAL, INTERVAL)
    actuals = {
        origin: tuple(prices[slot][0] for slot in target_slots(origin))
        for origin in origins
        if all(slot in prices for slot in target_slots(origin))
    }
    values, ready = price_grid(prices, start, origins[-1])
    raw_demand = demand_covariate(demand, start, stop - INTERVAL)
    if not np.isfinite(raw_demand).all():
        raise ValueError("Demand history does not provide an eligible value at the start of the training grid")
    count = HISTORY_DAYS * DAY // INTERVAL
    training = np.where(ready[:count] <= cutoff, values[:count], np.nan)
    demand_center = float(raw_demand[:count].mean())
    demand_scale = float(raw_demand[:count].std())
    if demand_scale == 0:
        raise ValueError("ARIMAX training requires variation in demand")
    scaled_demand = (raw_demand - demand_center) / demand_scale

    started = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        fitted = fit_arimax(training, scaled_demand[:count])
    fit_seconds = perf_counter() - started
    started = perf_counter()
    predictions = predict_arimax(fitted, values, ready, start, actuals, scaled_demand)
    inference_seconds = perf_counter() - started
    report = {
        "order": list(ORDER),
        "history_days": HISTORY_DAYS,
        "training_start": _aest(start),
        "training_cutoff": _aest(cutoff),
        "training_slots": count,
        "training_missing": int(np.isnan(training).sum()),
        "demand_covariate": "Latest eligible TOTALDEMAND as of target minus 60 minutes",
        "demand_training_mean_mw": demand_center,
        "demand_training_std_mw": demand_scale,
        "demand_coefficient_scaled": float(fitted.params[0]),
        "demand_coefficient_per_mw": float(fitted.params[0] / demand_scale),
        "coefficients": dict(zip(fitted.param_names, map(float, fitted.params), strict=True)),
        "converged": bool(fitted.mle_retvals["converged"]),
        "warnings": list(dict.fromkeys(str(item.message) for item in captured)),
        "fit_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "forecast_windows": len(predictions),
        "arimax_validation": score_mae(predictions, actuals),
    }
    return report, predictions


if __name__ == "__main__":
    print(json.dumps(run_arimax_validation()[0], indent=2))
