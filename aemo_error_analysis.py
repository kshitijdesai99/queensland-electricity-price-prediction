"""Task 12 — Error analysis of December 2026 test forecasts without retraining."""

import json
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import fmean, median
from tempfile import NamedTemporaryFile

from aemo_baseline import predict_persistence
from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import DATASET_DB, TEST_STOP, VALIDATION_STOP, open_dataset
from aemo_demand import load_demand_history
from aemo_evaluation import align_forecasts
from aemo_features import AEST, BUFFER, HORIZON, INTERVAL, load_price_history, target_slots
from aemo_test_evaluation import (
    CHRONOS_TEST_REPORT,
    MODEL_ORDER,
    TEST_DATASET_DB,
    XGBOOST_TEST_REPORT,
    load_combined_supply_history,
    load_test_aemo,
    load_test_xy,
)


ERROR_ANALYSIS_PATH = DATASET_DB.with_name("error_analysis.json")
PRICE_REGIMES = (
    ("Negative (< 0)", float("-inf"), 0.0),
    ("Normal (0–150)", 0.0, 150.0),
    ("High (150–250)", 150.0, 250.0),
    ("Spike (>= 250)", 250.0, float("inf")),
)
STEP_VOLATILITY_BINS = (
    ("Stable (< 5)", 0.0, 5.0),
    ("Moderate (5–20)", 5.0, 20.0),
    ("Rapid (20–50)", 20.0, 50.0),
    ("Sharp jump (>= 50)", 50.0, float("inf")),
)
WINDOW_RANGE_BINS = (
    ("Stable (< 15)", 0.0, 15.0),
    ("Moderate (15–50)", 15.0, 50.0),
    ("Volatile (50–100)", 50.0, 100.0),
    ("Extreme (>= 100)", 100.0, float("inf")),
)
ISSUE_OFFSET_BINS = (
    ("37–42 s", 0, 43),
    ("43–49 s", 43, 50),
    ("50–89 s", 50, 90),
    (">= 90 s", 90, 10_000),
)


def _aest(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


def classify_bin(value, bins):
    """Return the label of the half-open [low, high) bin containing value."""
    for label, low, high in bins:
        if low <= value < high:
            return label
    raise ValueError(f"Value {value!r} fell outside configured bins")


def _common_origins(forecasts, actuals):
    return sorted(
        origin for origin in actuals
        if all(origin in forecast for forecast in forecasts.values())
    )


def analyse_price_regimes(forecasts, actuals, *, regimes=PRICE_REGIMES):
    """Compute MAE, sample counts, and share of total absolute error by actual price regime."""
    origins = _common_origins(forecasts, actuals)
    total_samples = len(origins) * HORIZON
    total_abs_error = {
        name: sum(
            abs(forecasts[name][origin][step] - actuals[origin][step])
            for origin in origins for step in range(HORIZON)
        )
        for name in forecasts
    }
    bucket_errors = {label: {name: [] for name in forecasts} for label, _, _ in regimes}
    bucket_slots = {label: set() for label, _, _ in regimes}

    for origin in origins:
        targets = target_slots(origin)
        for step, target in enumerate(targets):
            actual = actuals[origin][step]
            label = classify_bin(actual, regimes)
            bucket_slots[label].add(target)
            for name in forecasts:
                bucket_errors[label][name].append(abs(forecasts[name][origin][step] - actual))

    rows = []
    for label, _, _ in regimes:
        n = len(next(iter(bucket_errors[label].values())))
        mae = {name: (fmean(bucket_errors[label][name]) if n else None) for name in forecasts}
        contribution = {
            name: (100.0 * sum(bucket_errors[label][name]) / total_abs_error[name] if n and total_abs_error[name] else 0.0)
            for name in forecasts
        }
        aemo_mae = mae.get("AEMO")
        vs_aemo = {
            name: (100.0 * (aemo_mae - mae[name]) / aemo_mae if n and aemo_mae else None)
            for name in forecasts
        }
        rows.append({
            "regime": label,
            "samples": n,
            "sample_share_pct": 100.0 * n / total_samples if total_samples else 0.0,
            "unique_intervals": len(bucket_slots[label]),
            "mae": mae,
            "error_contribution_pct": contribution,
            "vs_aemo_pct": vs_aemo,
        })
    return rows


def analyse_hourly_patterns(forecasts, actuals):
    """Compute MAE by AEST target hour of day (0–23) on common test windows."""
    origins = _common_origins(forecasts, actuals)
    errors = {hour: {name: [] for name in forecasts} for hour in range(24)}
    actual_by_hour = {hour: [] for hour in range(24)}

    for origin in origins:
        targets = target_slots(origin)
        for step, target in enumerate(targets):
            hour = datetime.fromtimestamp(target, AEST).hour
            actual = actuals[origin][step]
            actual_by_hour[hour].append(actual)
            for name in forecasts:
                errors[hour][name].append(abs(forecasts[name][origin][step] - actual))

    rows = []
    for hour in range(24):
        n = len(actual_by_hour[hour])
        mae = {name: (fmean(errors[hour][name]) if n else None) for name in forecasts}
        aemo_mae = mae.get("AEMO")
        vs_aemo = {
            name: (100.0 * (aemo_mae - mae[name]) / aemo_mae if n and aemo_mae else None)
            for name in forecasts
        }
        best = min(forecasts, key=lambda name: mae[name]) if n else None
        rows.append({
            "hour_aest": hour,
            "samples": n,
            "mean_actual_price": fmean(actual_by_hour[hour]) if n else None,
            "mae": mae,
            "vs_aemo_pct": vs_aemo,
            "best_model": best,
        })
    return rows


def analyse_price_volatility(forecasts, actuals, prices):
    """Compare MAE across step-to-step |ΔP| bins and 60-minute window price-range bins."""
    origins = _common_origins(forecasts, actuals)
    step_errors = {label: {name: [] for name in forecasts} for label, _, _ in STEP_VOLATILITY_BINS}
    total_abs = {
        name: sum(
            abs(forecasts[name][origin][step] - actuals[origin][step])
            for origin in origins for step in range(HORIZON)
        )
        for name in forecasts
    }
    for origin in origins:
        targets = target_slots(origin)
        for step, target in enumerate(targets):
            prev_slot = target - INTERVAL
            if prev_slot not in prices:
                continue
            delta = abs(actuals[origin][step] - prices[prev_slot][0])
            label = classify_bin(delta, STEP_VOLATILITY_BINS)
            for name in forecasts:
                step_errors[label][name].append(abs(forecasts[name][origin][step] - actuals[origin][step]))

    by_step_change = []
    for label, _, _ in STEP_VOLATILITY_BINS:
        n = len(next(iter(step_errors[label].values())))
        mae = {name: (fmean(step_errors[label][name]) if n else None) for name in forecasts}
        aemo_mae = mae.get("AEMO")
        by_step_change.append({
            "bucket": label,
            "samples": n,
            "mae": mae,
            "error_contribution_pct": {
                name: (100.0 * sum(step_errors[label][name]) / total_abs[name] if n and total_abs[name] else 0.0)
                for name in forecasts
            },
            "vs_aemo_pct": {
                name: (100.0 * (aemo_mae - mae[name]) / aemo_mae if n and aemo_mae else None)
                for name in forecasts
            },
        })

    range_errors = {label: {name: [] for name in forecasts} for label, _, _ in WINDOW_RANGE_BINS}
    range_windows = {label: 0 for label, _, _ in WINDOW_RANGE_BINS}
    for origin in origins:
        window_actuals = actuals[origin]
        span = max(window_actuals) - min(window_actuals)
        label = classify_bin(span, WINDOW_RANGE_BINS)
        range_windows[label] += 1
        for name in forecasts:
            range_errors[label][name].extend(
                abs(forecasts[name][origin][step] - window_actuals[step]) for step in range(HORIZON)
            )

    by_window_range = []
    for label, _, _ in WINDOW_RANGE_BINS:
        n = len(next(iter(range_errors[label].values())))
        mae = {name: (fmean(range_errors[label][name]) if n else None) for name in forecasts}
        aemo_mae = mae.get("AEMO")
        by_window_range.append({
            "bucket": label,
            "windows": range_windows[label],
            "samples": n,
            "mae": mae,
            "error_contribution_pct": {
                name: (100.0 * sum(range_errors[label][name]) / total_abs[name] if n and total_abs[name] else 0.0)
                for name in forecasts
            },
            "vs_aemo_pct": {
                name: (100.0 * (aemo_mae - mae[name]) / aemo_mae if n and aemo_mae else None)
                for name in forecasts
            },
        })

    return {"by_step_change": by_step_change, "by_window_range": by_window_range}


def analyse_five_minute_discrepancy(forecasts, actuals, prices, issue_times):
    """Decompose AEMO's 5-minute horizon advantage into availability lag vs residual edge."""
    origins = _common_origins(forecasts, actuals)
    origin_eligible_count = 0
    ready_delays = []
    buffered_errors = {name: [] for name in forecasts}
    unbuffered_pers_errors = []
    by_offset = {label: {**{name: [] for name in forecasts}, "Unbuffered Persistence": []} for label, _, _ in ISSUE_OFFSET_BINS}
    by_regime = {label: {**{name: [] for name in forecasts}, "Unbuffered Persistence": []} for label, _, _ in PRICE_REGIMES}

    for origin in origins:
        actual_5m = actuals[origin][0]
        orig_price, orig_changed = prices[origin]
        ready_at = max(origin, orig_changed + BUFFER) if orig_changed is not None else None
        if ready_at is not None:
            ready_delays.append(ready_at - origin)
            if ready_at <= origin:
                origin_eligible_count += 1

        unbuf_err = abs(orig_price - actual_5m)
        unbuffered_pers_errors.append(unbuf_err)
        for name in forecasts:
            buffered_errors[name].append(abs(forecasts[name][origin][0] - actual_5m))

        offset = issue_times[origin] - origin
        off_label = classify_bin(offset, ISSUE_OFFSET_BINS)
        by_offset[off_label]["Unbuffered Persistence"].append(unbuf_err)
        for name in forecasts:
            by_offset[off_label][name].append(abs(forecasts[name][origin][0] - actual_5m))

        reg_label = classify_bin(actual_5m, PRICE_REGIMES)
        by_regime[reg_label]["Unbuffered Persistence"].append(unbuf_err)
        for name in forecasts:
            by_regime[reg_label][name].append(abs(forecasts[name][origin][0] - actual_5m))

    pers_mae = fmean(buffered_errors["Persistence"])
    unbuf_mae = fmean(unbuffered_pers_errors)
    aemo_mae = fmean(buffered_errors["AEMO"])
    total_gap = pers_mae - aemo_mae
    lag_component = pers_mae - unbuf_mae
    residual_component = unbuf_mae - aemo_mae

    return {
        "windows": len(origins),
        "origin_slot_eligible_at_origin": origin_eligible_count,
        "origin_ready_delay_seconds": {
            "min": min(ready_delays),
            "median": median(ready_delays),
            "max": max(ready_delays),
        },
        "mae_5m": {
            **{name: fmean(buffered_errors[name]) for name in forecasts},
            "Unbuffered Persistence (origin)": unbuf_mae,
        },
        "gap_decomposition_vs_persistence": {
            "total_gap_aud_mwh": total_gap,
            "availability_lag_component_aud_mwh": lag_component,
            "availability_lag_share_pct": 100.0 * lag_component / total_gap if total_gap else 0.0,
            "residual_non_lag_component_aud_mwh": residual_component,
            "residual_non_lag_share_pct": 100.0 * residual_component / total_gap if total_gap else 0.0,
        },
        "by_issue_offset": [
            {
                "offset_bucket": label,
                "windows": len(by_offset[label]["AEMO"]),
                "mae_5m": {
                    k: (fmean(v) if v else None) for k, v in by_offset[label].items()
                },
            }
            for label, _, _ in ISSUE_OFFSET_BINS
        ],
        "by_price_regime_5m": [
            {
                "regime": label,
                "windows": len(by_regime[label]["AEMO"]),
                "mae_5m": {
                    k: (fmean(v) if v else None) for k, v in by_regime[label].items()
                },
            }
            for label, _, _ in PRICE_REGIMES
        ],
    }


def analyse_december_3(forecasts, actuals, prices, demand, supply):
    """Build daily market context, 5-minute Dec 3 series, and largest Dec 3 error windows."""
    dec_start = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    daily_market = []
    by_day_slots = defaultdict(list)
    for slot in sorted(prices):
        if slot >= dec_start:
            by_day_slots[datetime.fromtimestamp(slot, AEST).date().isoformat()].append(slot)

    for day in sorted(by_day_slots):
        slots = by_day_slots[day]
        ps = [prices[s][0] for s in slots]
        ds = [demand[s][0] for s in slots]
        av = [supply["available_generation"][s][0] for s in slots]
        ni = [supply["net_interchange"][s][0] for s in slots]
        margins = [supply["available_generation"][s][0] - demand[s][0] for s in slots]
        jumps = [abs(ps[i] - ps[i - 1]) for i in range(1, len(ps))]
        daily_market.append({
            "date": day,
            "intervals": len(slots),
            "price_mean": fmean(ps),
            "price_max": max(ps),
            "intervals_ge_200": sum(p >= 200.0 for p in ps),
            "demand_max_mw": max(ds),
            "avail_gen_min_mw": min(av),
            "reserve_margin_min_mw": min(margins),
            "net_interchange_max_mw": max(ni),
            "step_change_mean": fmean(jumps) if jumps else 0.0,
            "step_change_max": max(jumps) if jumps else 0.0,
        })

    # Build 5-minute Dec 3 series aligned to target timestamp for horizons 5m (idx 0), 30m (idx 5), 60m (idx 11)
    dec3_slots = by_day_slots.get("2026-12-03", [])
    series = []
    for slot in dec3_slots:
        row = {
            "timestamp": _aest(slot),
            "time_hm": datetime.fromtimestamp(slot, AEST).strftime("%H:%M"),
            "actual_price": prices[slot][0],
            "demand_mw": demand[slot][0],
            "available_generation_mw": supply["available_generation"][slot][0],
            "dispatchable_generation_mw": supply["dispatchable_generation"][slot][0],
            "scheduled_solar_mw": supply["scheduled_solar"][slot][0],
            "scheduled_wind_mw": supply["scheduled_wind"][slot][0],
            "net_interchange_mw": supply["net_interchange"][slot][0],
            "reserve_margin_mw": supply["available_generation"][slot][0] - demand[slot][0],
        }
        for label, step in (("5m", 0), ("30m", 5), ("60m", 11)):
            origin = slot - (step + 1) * INTERVAL
            for model_key, field_prefix in (("Chronos-2 C", "chronos"), ("XGBoost C", "xgb"), ("AEMO", "aemo")):
                val = forecasts[model_key][origin][step] if origin in forecasts[model_key] else None
                row[f"{field_prefix}_{label}"] = val
        series.append(row)

    # Top 10 largest window errors on Dec 3 (ranked by mean of Chronos-2 C and XGBoost C window MAE)
    dec3_origins = [
        origin for origin in _common_origins(forecasts, actuals)
        if datetime.fromtimestamp(target_slots(origin)[0], AEST).date().isoformat() == "2026-12-03"
    ]
    window_rows = []
    for origin in dec3_origins:
        targets = target_slots(origin)
        obs = actuals[origin]
        maes = {
            name: fmean(abs(forecasts[name][origin][i] - obs[i]) for i in range(HORIZON))
            for name in forecasts
        }
        t0 = targets[0]
        window_rows.append({
            "origin": _aest(origin),
            "target_start": _aest(t0),
            "target_end": _aest(targets[-1]),
            "actual_min": min(obs),
            "actual_max": max(obs),
            "demand_mw": demand[t0][0],
            "solar_mw": supply["scheduled_solar"][t0][0],
            "net_interchange_mw": supply["net_interchange"][t0][0],
            "reserve_margin_mw": supply["available_generation"][t0][0] - demand[t0][0],
            "mae": maes,
            "mean_model_mae": 0.5 * (maes["Chronos-2 C"] + maes["XGBoost C"]),
        })
    top_errors = sorted(window_rows, key=lambda r: r["mean_model_mae"], reverse=True)[:10]

    return {
        "daily_market": daily_market,
        "dec3_series": series,
        "top_error_windows": top_errors,
        "observed_relationships": [
            "3 December recorded the highest mean price (105.7 AUD/MWh), highest 5-minute price volatility "
            "(mean |ΔP| = 13.09 AUD/MWh vs 4.41–6.09 on Dec 1–2 and 4–5), and 31 of the 33 test intervals >= 200 AUD/MWh.",
            "Errors peaked between 17:00 and 20:30 AEST when actual prices surged from ~125 AUD/MWh to a 298.78 AUD/MWh "
            "plateau (17:45–19:30) before dropping abruptly back to ~125 AUD/MWh.",
            "This evening surge coincided with rapid semi-scheduled solar ramp-down (2,921 MW at 15:00 to 91 MW at 18:00 "
            "and 0 MW by 19:00), evening demand reaching 8,367 MW, peak net exports (+1,336 MW), and the tightest "
            "reserve margin of the test period (2,768 MW).",
            "Midday on 3 December (11:00–14:55 AEST) also saw sharp negative-to-positive swings where AEMO MAE reached "
            "45–47 AUD/MWh while Chronos-2 C and XGBoost C stayed at 16.8–22.1 AUD/MWh.",
        ],
        "suspected_causes": [
            "Strategic rebidding and steep generator offer stacks just below the 300 AUD/MWh cap-contract strike price "
            "(consistent with the flat 298.77–298.78 AUD/MWh plateau, though unverified without bid-stack data).",
            "High southern-region (NSW) prices or interconnector demand pulling +1,336 MW of net exports out of Queensland "
            "(external regional prices and QNI constraint equations are not included in our QLD1-only dataset).",
            "Unit-level thermal outages, ramp-rate limits, or transmission/FCAS constraints not visible in regional "
            "aggregate AVAILABLEGENERATION.",
        ],
    }


def run_error_analysis():
    """Run Task 12 error analysis on existing December test forecasts without retraining."""
    with closing(open_dataset(TEST_DATASET_DB)) as dataset:
        inputs, actuals = load_test_xy(dataset)

    xgb = {
        int(origin): tuple(values)
        for origin, values in json.loads(XGBOOST_TEST_REPORT.read_text())["forecasts"]["XGBoost C"].items()
    }
    chronos = {
        int(origin): tuple(values)
        for origin, values in json.loads(CHRONOS_TEST_REPORT.read_text())["forecasts"]["Chronos-2 C"].items()
    }
    persistence = predict_persistence(inputs)

    with closing(open_cleaned(CLEAN_DB)) as cleaned:
        aligned = align_forecasts(chronos, load_test_aemo(cleaned), actuals)
        prices = load_price_history(cleaned, "2026-11-30 23:00:00+10:00", TEST_STOP)
        demand = load_demand_history(cleaned, VALIDATION_STOP, TEST_STOP)

    supply = load_combined_supply_history(VALIDATION_STOP, TEST_STOP)
    forecasts = {
        "Chronos-2 C": chronos,
        "XGBoost C": xgb,
        "Persistence": persistence,
        "AEMO": aligned["benchmark"],
    }

    dec_start = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    dec_prices = [v[0] for k, v in prices.items() if k >= dec_start]
    regimes = analyse_price_regimes(forecasts, actuals)
    hourly = analyse_hourly_patterns(forecasts, actuals)
    volatility = analyse_price_volatility(forecasts, actuals, prices)
    dec3 = analyse_december_3(forecasts, actuals, prices, demand, supply)
    five_min = analyse_five_minute_discrepancy(forecasts, actuals, prices, aligned["issue_times"])

    outperform_hours = [
        row["hour_aest"] for row in hourly
        if row["vs_aemo_pct"]["Chronos-2 C"] > 0 and row["vs_aemo_pct"]["XGBoost C"] > 0
    ]
    underperform_hours = [
        row["hour_aest"] for row in hourly
        if row["vs_aemo_pct"]["Chronos-2 C"] < 0 and row["vs_aemo_pct"]["XGBoost C"] < 0
    ]

    return {
        "metadata": {
            "common_windows": len(_common_origins(forecasts, actuals)),
            "target_step_samples": len(_common_origins(forecasts, actuals)) * HORIZON,
            "december_price_min": min(dec_prices),
            "december_price_max": max(dec_prices),
            "intervals_ge_300": sum(p >= 300.0 for p in dec_prices),
            "retrained_or_modified_models": False,
        },
        "price_regimes": regimes,
        "hourly_patterns": {
            "by_hour": hourly,
            "both_beat_aemo_hours": outperform_hours,
            "both_trail_aemo_hours": underperform_hours,
        },
        "volatility": volatility,
        "december_3": dec3,
        "five_minute_discrepancy": five_min,
        "summary": {
            "model_comparison": [
                {
                    "model": "Chronos-2 C",
                    "strengths": "Lowest overall MAE (11.754 AUD/MWh, +12.59% vs AEMO); strongest in negative and normal regimes and at 35–60 min horizons; zero training time.",
                    "weaknesses": "Slowest inference (178.1 s on CPU for 1,634 windows); lags abrupt spike onset/collapse on 3 Dec; constrained by the 5-min availability buffer at horizon 1.",
                },
                {
                    "model": "XGBoost C",
                    "strengths": "Beat AEMO on all 6 test days (11.914 AUD/MWh, +11.40% vs AEMO); fastest ML inference (0.0057 s) and quick 90-day refit (1.84 s); slightly better than Chronos-2 C during the 3 Dec spike.",
                    "weaknesses": "Slightly higher MAE than Chronos-2 C at 40–60 min horizons and in negative/normal regimes; requires periodic refitting and explicit feature engineering.",
                },
                {
                    "model": "AEMO P5MIN",
                    "strengths": "Dominant at the 5-minute horizon (5.717 AUD/MWh) thanks to live dispatch/SCADA visibility and 37–156 s later issue times; tracks abrupt spike ramp-up/down better than historical-only models.",
                    "weaknesses": "Error degrades steeply beyond 10 minutes (18.319 AUD/MWh at 60 min), especially during midday solar volatility and negative/normal price regimes.",
                },
                {
                    "model": "Persistence",
                    "strengths": "Zero training cost and trivial inference; competitive at 5 min under the same availability buffer.",
                    "weaknesses": "Worst overall MAE (14.548 AUD/MWh, −8.19% vs AEMO); fails completely during diurnal ramps and volatile intervals.",
                },
            ],
            "limitations": [
                "Short 6-day test window (1–6 December 2026) with zero extreme NEM cap spikes >= 300 AUD/MWh (max 298.78 AUD/MWh).",
                "QLD1-only covariates: no neighbouring region (NSW1) prices, interconnector constraint equations, or generator bid-stack data.",
                "Conservative 5-minute LASTCHANGED availability buffer excludes the interval ending at origin 100% of the time in December, whereas live retrieval tests showed DispatchIS reports are downloadable ~4 min before settlement.",
                "No probabilistic uncertainty / quantile interval evaluation yet (point MAE only).",
            ],
            "future_improvements": [
                "Evaluate live-aligned availability (using actual public retrieval timing rather than the 300 s LASTCHANGED buffer) to quantify the real-time 5-minute gap.",
                "Incorporate exogenous market signals available before dispatch: AEMO P5MIN demand/intermittent-generation predispatch forecasts as future covariates for Chronos-2, plus NSW1 prices and interconnector limits.",
                "Explore simple horizon-aware blending (e.g., weighting AEMO P5MIN at 5 min and Chronos-2 C / XGBoost C at 10–60 min) on a fresh validation split.",
                "Extend evaluation across multiple seasons including genuine >$1,000/MWh extreme price-spike events.",
            ],
        },
    }


def write_error_analysis(report, path=ERROR_ANALYSIS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as output:
        json.dump(report, output, allow_nan=False)
    Path(output.name).replace(path)
    return path


if __name__ == "__main__":
    result = run_error_analysis()
    out = write_error_analysis(result)
    print(out)
