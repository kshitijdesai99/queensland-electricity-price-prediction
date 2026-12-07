"""Match forecast windows and calculate absolute errors on a common sample."""

from collections import defaultdict
from statistics import fmean

from aemo_features import HORIZON, target_slots


def align_forecasts(model_forecasts, benchmark_rows, actuals):
    """Match epoch cutoffs to AEMO runs and their exact target intervals.

    AEMO labels a run by its first target. Keep its recorded issue time separate
    from the model's nominal input cutoff. The issue must fall between that
    cutoff and the first target, so the prepared model inputs are already eligible.
    """
    benchmark_by_run = defaultdict(dict)
    for run, target, issue, price in benchmark_rows:
        if target in benchmark_by_run[run]:
            raise ValueError(f"Duplicate benchmark forecast for run {run}, target {target}")
        benchmark_by_run[run][target] = (issue, price)

    result = {"model": {}, "benchmark": {}, "actuals": {}, "issue_times": {}, "unmatched": {}}
    for origin, prediction in model_forecasts.items():
        targets = target_slots(origin)
        run = benchmark_by_run.get(targets[0])
        if origin not in actuals:
            reason = "Missing actuals"
        elif run is None:
            reason = "Missing AEMO run"
        elif any(target not in run for target in targets):
            reason = "Missing AEMO targets"
        else:
            issues = {run[target][0] for target in targets}
            if None in issues:
                reason = "Missing AEMO issue time"
            elif len(issues) != 1:
                reason = "Inconsistent AEMO issue times"
            else:
                issue = issues.pop()
                if origin <= issue <= targets[0]:
                    result["model"][origin] = prediction
                    result["benchmark"][origin] = tuple(run[target][1] for target in targets)
                    result["actuals"][origin] = actuals[origin]
                    result["issue_times"][origin] = issue
                    continue
                reason = "AEMO issue time outside the run's cutoff interval"
        result["unmatched"][origin] = reason
    return result


def score_mae(predictions, actuals):
    """Calculate equally weighted MAE overall and for each of the 12 horizons."""
    if not predictions or predictions.keys() != actuals.keys():
        raise ValueError("MAE requires matching, nonempty prediction and actual windows")
    errors = [[] for _ in range(HORIZON)]
    for origin, forecast in predictions.items():
        observed = actuals[origin]
        if len(forecast) != HORIZON or len(observed) != HORIZON:
            raise ValueError(f"Expected {HORIZON} predictions and actuals at {origin}")
        for horizon, (predicted, actual) in enumerate(zip(forecast, observed, strict=True)):
            errors[horizon].append(abs(predicted - actual))
    by_horizon = [fmean(horizon_errors) for horizon_errors in errors]
    return {"windows": len(predictions), "overall_mae": fmean(by_horizon), "mae_by_horizon": by_horizon}


def compare_forecasts(forecasts, actuals):
    """Score on the origins shared by every forecast and the actuals."""
    common = {
        origin: values for origin, values in actuals.items()
        if all(origin in forecast for forecast in forecasts.values())
    }
    return {
        name: score_mae({origin: forecast[origin] for origin in common}, common)
        for name, forecast in forecasts.items()
    }
