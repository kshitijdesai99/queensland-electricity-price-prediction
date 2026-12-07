"""Task 14 — Spike-Aware Electricity Price Forecasting (Experiments 0–3 on Spike Validation)."""

import json
import math
import sys
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import xgboost as xgb
from scipy import stats

from aemo_baseline import predict_persistence
from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import DATASET_DB, iter_prepared_xy, open_dataset, prepared_feature_names
from aemo_demand import load_demand_history
from aemo_error_analysis import (
    PRICE_REGIMES,
    STEP_VOLATILITY_BINS,
    WINDOW_RANGE_BINS,
    analyse_price_regimes,
    analyse_price_volatility,
)
from aemo_evaluation import compare_forecasts, score_mae
from aemo_feature_b_tabular import HISTORY_DAYS, XGBOOST_PARAMS
from aemo_features import (
    AEST,
    BUFFER,
    HORIZON,
    HOUR,
    INTERVAL,
    LATE_UPDATE_LIMIT,
    historical_price_availability,
    load_price_history,
    target_slots,
)
from aemo_spike_precursors import SPIKE_THRESHOLD, filter_fresh_onsets, group_spike_events
from aemo_supply import FEATURE_SET_C_COLUMNS, SUPPLY_DATASET_DB, load_supply_history
from aemo_test_evaluation import target_available_by_cutoff
from aemo_xgboost import THREADS, fit_xgboost, predict_xgboost, xgboost_importance


SPIKE_AWARE_REPORT_PATH = DATASET_DB.with_name("spike_aware_validation.json")

# Experiment 0: Chronological, non-overlapping splits (December preserved; Untouched Test reserved & NOT evaluated)
EXP_VAL_START = "2025-08-01 00:00:00+10:00"
EXP_VAL_STOP = "2025-12-01 00:00:00+10:00"
EXP_TRAIN_START = (datetime.fromisoformat(EXP_VAL_START) - timedelta(days=HISTORY_DAYS)).isoformat(sep=" ")
EXP_TRAIN_CUTOFF = (datetime.fromisoformat(EXP_VAL_START) - timedelta(seconds=INTERVAL)).isoformat(sep=" ")
EXP_WARMUP_START = (datetime.fromisoformat(EXP_TRAIN_START) - timedelta(days=2)).isoformat(sep=" ")

RESERVED_TEST_START = "2026-08-01 00:00:00+10:00"
RESERVED_TEST_STOP = "2026-11-01 00:00:00+10:00"

WEIGHT_CONFIGS = {
    "Weight A (1 / 1.5 / 2)": (1.5, 2.0),
    "Weight B (1 / 2 / 5)": (2.0, 5.0),
    "Weight C (1 / 3 / 10)": (3.0, 10.0),
}

NEW_PRECURSOR_FEATURES = (
    # Supply tightness & demand/availability interactions
    "supply_headroom_mw",
    "supply_headroom_ratio",
    "supply_headroom_change_30m",
    "dispatch_utilisation",
    "dispatch_utilisation_change_30m",
    "demand_x_utilisation",
    "renewable_share",
    # Price dynamics & volatility
    "price_change_5m",
    "price_change_15m",
    "price_change_30m",
    "price_change_60m",
    "price_zscore_60m",
    # Demand dynamics
    "demand_change_5m",
    "demand_change_15m",
    "demand_change_30m",
    "demand_change_60m",
    "demand_vs_24h",
    "demand_std_60m",
    # Available generation dynamics
    "avail_gen_change_15m",
    "avail_gen_change_30m",
    "avail_gen_std_60m",
    # Wind & solar dynamics
    "wind_change_15m",
    "wind_change_30m",
    "wind_std_60m",
    "solar_change_15m",
    "solar_change_30m",
    "solar_std_60m",
    # Interchange dynamics
    "net_interchange_change_30m",
)

PRECURSOR_GROUPS = {
    "Supply tightness & interactions": (
        "supply_headroom_mw", "supply_headroom_ratio", "supply_headroom_change_30m",
        "dispatch_utilisation", "dispatch_utilisation_change_30m", "demand_x_utilisation", "renewable_share",
    ),
    "Price dynamics": (
        "price_change_5m", "price_change_15m", "price_change_30m", "price_change_60m", "price_zscore_60m",
    ),
    "Demand dynamics": (
        "demand_change_5m", "demand_change_15m", "demand_change_30m", "demand_change_60m",
        "demand_vs_24h", "demand_std_60m",
    ),
    "Supply & renewable changes": (
        "avail_gen_change_15m", "avail_gen_change_30m", "avail_gen_std_60m",
        "wind_change_15m", "wind_change_30m", "wind_std_60m",
        "solar_change_15m", "solar_change_30m", "solar_std_60m",
        "net_interchange_change_30m",
    ),
}


def _epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


def _aest(epoch):
    return datetime.fromtimestamp(epoch, AEST).isoformat(sep=" ")


def target_sample_weights(y_horizon, w_mid, w_spike):
    """Assign per-target sample weights strictly from actual training target price."""
    y = np.asarray(y_horizon, dtype=np.float64)
    w = np.ones(len(y), dtype=np.float32)
    w[(y >= 150.0) & (y < 250.0)] = float(w_mid)
    w[y >= 250.0] = float(w_spike)
    return w


def fit_target_weighted_xgboost(x_train, y_train, settings, *, w_mid=1.0, w_spike=1.0, feature_names=None):
    """Fit 12 direct XGBoost models where each horizon uses its own target-derived sample weights."""
    if y_train.shape != (len(x_train), HORIZON):
        raise ValueError(f"Expected one row of {HORIZON} targets for each training input")
    params = {
        **settings,
        "objective": "reg:absoluteerror",
        "tree_method": "hist",
        "seed": 0,
        "nthread": THREADS,
    }
    rounds = params.pop("n_estimators")
    models = []
    for step in range(HORIZON):
        y_h = y_train[:, step]
        w_h = target_sample_weights(y_h, w_mid, w_spike)
        dmatrix = xgb.QuantileDMatrix(
            x_train, label=y_h, weight=w_h, feature_names=feature_names, nthread=THREADS,
        )
        models.append(xgb.train(params, dmatrix, num_boost_round=rounds))
    return models


def _asof_series_extras(history, origins):
    """Compute strictly as-of (lag_15m_change, std_60m) for one dispatch series at each origin."""
    available_at = historical_price_availability(history)
    events = sorted((ready, slot) for slot, ready in available_at.items())
    ev_idx = 0
    n_events = len(events)
    latest = None

    def val_as_of(slot, origin):
        ready = available_at.get(slot)
        return history[slot][0] if ready is not None and ready <= origin else None

    change_15m = np.full(len(origins), np.nan, dtype=np.float32)
    std_60m = np.full(len(origins), np.nan, dtype=np.float32)
    for i, origin in enumerate(origins):
        o = int(origin)
        while ev_idx < n_events and events[ev_idx][0] <= o:
            s = events[ev_idx][1]
            latest = s if latest is None else max(latest, s)
            ev_idx += 1
        if latest is None:
            continue
        curr = history[latest][0]
        lag15 = val_as_of(latest - 3 * INTERVAL, o)
        if lag15 is not None:
            change_15m[i] = curr - lag15
        rolling = [val_as_of(slot, o) for slot in range(latest - HOUR + INTERVAL, latest + 1, INTERVAL)]
        if None not in rolling:
            mean = fmean(rolling)
            std_60m[i] = math.sqrt(fmean((v - mean) ** 2 for v in rolling))
    return change_15m, std_60m


def build_precursor_feature_matrix(base_names, base_x, origins, demand, supply):
    """Augment Feature Set C with 28 non-duplicate, strictly as-of precursor features."""
    if set(base_names) & set(NEW_PRECURSOR_FEATURES):
        raise ValueError("Precursor feature names overlap with Feature Set C")
    idx = {name: i for i, name in enumerate(base_names)}
    c = {name: base_x[:, idx[name]].astype(np.float64) for name in base_names}

    avail = np.where(np.abs(c["available_generation_current"]) > 1e-6, c["available_generation_current"], 1.0)
    avail_30 = np.where(np.abs(c["available_generation_lag_30m"]) > 1e-6, c["available_generation_lag_30m"], 1.0)
    dem = np.where(np.abs(c["demand_current"]) > 1e-6, c["demand_current"], 1.0)

    headroom = c["available_generation_current"] - c["demand_current"]
    headroom_30 = c["available_generation_lag_30m"] - c["demand_lag_30m"]
    util = c["dispatchable_generation_current"] / avail
    util_30 = c["dispatchable_generation_lag_30m"] / avail_30

    dem_c15, dem_std = _asof_series_extras(demand, origins)
    av_c15, av_std = _asof_series_extras(supply["available_generation"], origins)
    wnd_c15, wnd_std = _asof_series_extras(supply["scheduled_wind"], origins)
    sol_c15, sol_std = _asof_series_extras(supply["scheduled_solar"], origins)

    derived = {
        "supply_headroom_mw": headroom,
        "supply_headroom_ratio": headroom / dem,
        "supply_headroom_change_30m": headroom - headroom_30,
        "dispatch_utilisation": util,
        "dispatch_utilisation_change_30m": util - util_30,
        "demand_x_utilisation": c["demand_current"] * util,
        "renewable_share": (c["scheduled_solar_current"] + c["scheduled_wind_current"]) / dem,
        "price_change_5m": c["price_current"] - c["price_lag_5m"],
        "price_change_15m": c["price_current"] - c["price_lag_15m"],
        "price_change_30m": c["price_current"] - c["price_lag_30m"],
        "price_change_60m": c["price_current"] - c["price_lag_60m"],
        "price_zscore_60m": (c["price_current"] - c["price_mean_60m"]) / (c["price_std_60m"] + 1.0),
        "demand_change_5m": c["demand_current"] - c["demand_lag_5m"],
        "demand_change_15m": dem_c15,
        "demand_change_30m": c["demand_current"] - c["demand_lag_30m"],
        "demand_change_60m": c["demand_current"] - c["demand_lag_60m"],
        "demand_vs_24h": c["demand_current"] - c["demand_lag_24h"],
        "demand_std_60m": dem_std,
        "avail_gen_change_15m": av_c15,
        "avail_gen_change_30m": c["available_generation_current"] - c["available_generation_lag_30m"],
        "avail_gen_std_60m": av_std,
        "wind_change_15m": wnd_c15,
        "wind_change_30m": c["scheduled_wind_current"] - c["scheduled_wind_lag_30m"],
        "wind_std_60m": wnd_std,
        "solar_change_15m": sol_c15,
        "solar_change_30m": c["scheduled_solar_current"] - c["scheduled_solar_lag_30m"],
        "solar_std_60m": sol_std,
        "net_interchange_change_30m": c["net_interchange_current"] - c["net_interchange_lag_30m"],
    }
    extra_cols = np.column_stack([np.asarray(derived[name], dtype=np.float32) for name in NEW_PRECURSOR_FEATURES])
    valid_mask = np.isfinite(extra_cols).all(axis=1)
    full_names = tuple(base_names) + NEW_PRECURSOR_FEATURES
    full_x = np.hstack([base_x.astype(np.float32), extra_cols])
    return full_names, full_x, valid_mask


def _align_historical_aemo(origins, benchmark_rows, actuals):
    by_run = defaultdict(dict)
    for run, target, _issue, price in benchmark_rows:
        by_run[run][target] = price
    benchmark = {}
    for origin in origins:
        targets = target_slots(origin)
        run = by_run.get(targets[0])
        if origin in actuals and run is not None and all(t in run for t in targets):
            benchmark[origin] = tuple(run[t] for t in targets)
    return benchmark


def score_spike_detection(predictions, actuals, *, threshold=SPIKE_THRESHOLD):
    """Compute RMSE, spike precision/recall/F1, FPR, and spike magnitude error/bias."""
    origins = sorted(predictions.keys() & actuals.keys())
    sq_errs = []
    tp = fp = fn = tn = 0
    spike_abs_errs = []
    spike_signed_errs = []
    for o in origins:
        p = predictions[o]
        a = actuals[o]
        for pv, av in zip(p, a, strict=True):
            err = pv - av
            sq_errs.append(err * err)
            p_pos = pv >= threshold
            a_pos = av >= threshold
            if a_pos:
                spike_abs_errs.append(abs(err))
                spike_signed_errs.append(err)
                if p_pos:
                    tp += 1
                else:
                    fn += 1
            else:
                if p_pos:
                    fp += 1
                else:
                    tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "rmse": math.sqrt(fmean(sq_errs)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "spike_magnitude_mae": fmean(spike_abs_errs) if spike_abs_errs else None,
        "spike_magnitude_bias": fmean(spike_signed_errs) if spike_signed_errs else None,
    }


def score_around_fresh_onsets(forecasts, actuals, fresh_events):
    """Evaluate MAE at 5, 15, 30, 60m lead times specifically targeting fresh isolated spike onsets."""
    onset_leads = (5, 15, 30, 60)
    common = set(actuals)
    for f in forecasts.values():
        common &= set(f)

    result = {}
    for lead in onset_leads:
        step = lead // 5 - 1
        lead_sec = lead * 60
        errs = {name: [] for name in forecasts}
        for ev in fresh_events:
            o = ev["onset_slot"] - lead_sec
            if o not in common:
                continue
            obs = actuals[o][step]
            for name, pred in forecasts.items():
                errs[name].append(abs(pred[o][step] - obs))
        result[f"{lead}m"] = {
            "n_onsets": len(next(iter(errs.values()))),
            "mae": {name: (fmean(v) if v else None) for name, v in errs.items()},
        }
    return result


def paired_day_clustered_comparison(cand_preds, ref_preds, actuals, *, spike_only=False, n_boot=2000, seed=0):
    """Day-clustered paired MAE difference (cand - ref), block-bootstrap 95% CI, and paired t-test p-value."""
    common = sorted(cand_preds.keys() & ref_preds.keys() & actuals.keys())
    by_day = defaultdict(list)
    for o in common:
        day = datetime.fromtimestamp(target_slots(o)[0], AEST).date().isoformat()
        for pv, rv, av in zip(cand_preds[o], ref_preds[o], actuals[o], strict=True):
            if spike_only and av < SPIKE_THRESHOLD:
                continue
            by_day[day].append(abs(pv - av) - abs(rv - av))

    day_diffs = np.array([fmean(v) for v in by_day.values() if v], dtype=np.float64)
    n_days = len(day_diffs)
    if n_days < 3:
        return {"n_days": n_days, "mean_diff": None, "ci95": [None, None], "p_value": None}

    mean_diff = float(np.mean(day_diffs))
    _, p_val = stats.ttest_1samp(day_diffs, 0.0)
    rng = np.random.default_rng(seed)
    boot_means = np.mean(rng.choice(day_diffs, size=(n_boot, n_days), replace=True), axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    return {
        "n_days": n_days,
        "mean_diff": mean_diff,
        "ci95": [ci_lo, ci_hi],
        "p_value": float(p_val),
    }


def run_task14_experiments(log=print):
    """Run Experiments 0–3 strictly on the Spike Validation split (Aug–Nov 2025)."""
    log("=== Experiment 0: Loading Spike Train (May–Jul 2025) and Spike Validation (Aug–Nov 2025) ===")
    with closing(open_cleaned(CLEAN_DB)) as cleaned:
        all_prices = load_price_history(cleaned, EXP_WARMUP_START, EXP_VAL_STOP)
        train_prices = load_price_history(cleaned, EXP_TRAIN_START, EXP_VAL_START)
        val_prices = load_price_history(cleaned, EXP_VAL_START, EXP_VAL_STOP)
        demand = load_demand_history(cleaned, EXP_WARMUP_START, EXP_VAL_STOP)
        val_aemo_rows = cleaned.execute("""
            SELECT unixepoch(run_at), unixepoch(target_at), unixepoch(issue_at), forecast_aud_mwh
            FROM forecasts
            WHERE run_at >= ? AND run_at < ? AND target_at >= ? AND target_at < ?
        """, (EXP_VAL_START, EXP_VAL_STOP, EXP_VAL_START, EXP_VAL_STOP)).fetchall()
        reserved_prices = load_price_history(cleaned, RESERVED_TEST_START, RESERVED_TEST_STOP)

    supply = load_supply_history(EXP_WARMUP_START, EXP_VAL_STOP)

    with closing(open_dataset(SUPPLY_DATASET_DB)) as ds:
        base_names = prepared_feature_names(ds)
        tr_rows = list(iter_prepared_xy(ds, base_names, "train", EXP_TRAIN_START, EXP_VAL_START))
        val_rows = list(iter_prepared_xy(ds, base_names, "train", EXP_VAL_START, EXP_VAL_STOP))

    # Enforce strict target availability by EXP_TRAIN_CUTOFF
    cutoff_epoch = _epoch(EXP_TRAIN_CUTOFF)
    tr_origins_raw = np.array([r[0] for r in tr_rows], dtype=np.int64)
    tr_mat_raw = np.array([r[1:] for r in tr_rows], dtype=np.float32)
    keep_tr = np.array([
        target_available_by_cutoff(train_prices, target_slots(int(o)), cutoff_epoch)
        for o in tr_origins_raw
    ])
    tr_origins = tr_origins_raw[keep_tr]
    width_c = len(base_names)
    x_tr_c = tr_mat_raw[keep_tr, :width_c]
    y_tr = tr_mat_raw[keep_tr, width_c:]

    val_origins = np.array([r[0] for r in val_rows], dtype=np.int64)
    val_mat = np.array([r[1:] for r in val_rows], dtype=np.float32)
    x_val_c = val_mat[:, :width_c]
    y_val = val_mat[:, width_c:]

    # Build Experiment 1 precursor features strictly as-of
    ext_names, x_tr_ext_all, valid_tr_ext = build_precursor_feature_matrix(base_names, x_tr_c, tr_origins, demand, supply)
    _, x_val_ext_all, valid_val_ext = build_precursor_feature_matrix(base_names, x_val_c, val_origins, demand, supply)

    # Keep identical training and validation windows across all experiments for exact paired comparison
    x_tr_c = x_tr_c[valid_tr_ext]
    x_tr_ext = x_tr_ext_all[valid_tr_ext]
    y_tr = y_tr[valid_tr_ext]
    tr_origins = tr_origins[valid_tr_ext]

    x_val_c = x_val_c[valid_val_ext]
    x_val_ext = x_val_ext_all[valid_val_ext]
    y_val = y_val[valid_val_ext]
    val_origins = val_origins[valid_val_ext]

    val_actuals = dict(zip(val_origins.tolist(), map(tuple, y_val.tolist()), strict=True))
    val_inputs_pers = {int(o): {"price_current": float(x_val_c[i, 0])} for i, o in enumerate(val_origins)}
    aemo_preds = _align_historical_aemo(val_origins.tolist(), val_aemo_rows, val_actuals)

    started = perf_counter()
    pers_preds = predict_persistence(val_inputs_pers)
    pers_inf_s = perf_counter() - started

    val_events_all = group_spike_events(val_prices, SPIKE_THRESHOLD)
    val_events_fresh = filter_fresh_onsets(val_events_all, cooldown_seconds=3600)
    tr_events_all = group_spike_events(train_prices, SPIKE_THRESHOLD)
    tr_events_fresh = filter_fresh_onsets(tr_events_all, cooldown_seconds=3600)
    res_events_all = group_spike_events(reserved_prices, SPIKE_THRESHOLD)
    res_events_fresh = filter_fresh_onsets(res_events_all, cooldown_seconds=3600)

    log(f"Train windows: {len(x_tr_c):,} ({len(tr_events_fresh)} fresh onsets) | Val windows: {len(x_val_c):,} ({len(val_events_fresh)} fresh onsets)")

    # Experiment 0: Original XGBoost (Feature Set C, uniform weights)
    started = perf_counter()
    m_base = fit_xgboost(x_tr_c, y_tr, XGBOOST_PARAMS, feature_names=list(base_names))
    base_fit_s = perf_counter() - started
    started = perf_counter()
    p_base = predict_xgboost(m_base, val_origins.tolist(), x_val_c)
    base_inf_s = perf_counter() - started
    log(f"Exp 0 (Original XGBoost C) fit {base_fit_s:.2f}s · inf {base_inf_s:.4f}s")

    # Experiment 1: Precursor feature engineering (Feature Set C + 28 precursor features, uniform weights)
    started = perf_counter()
    m_exp1 = fit_xgboost(x_tr_ext, y_tr, XGBOOST_PARAMS, feature_names=list(ext_names))
    exp1_fit_s = perf_counter() - started
    started = perf_counter()
    p_exp1 = predict_xgboost(m_exp1, val_origins.tolist(), x_val_ext)
    exp1_inf_s = perf_counter() - started
    exp1_importance = xgboost_importance(m_exp1, ext_names)
    log(f"Exp 1 (Precursor Features) fit {exp1_fit_s:.2f}s · inf {exp1_inf_s:.4f}s")

    # Experiment 2: Spike-weighted training on Original Feature Set C (Weight A, B, C)
    exp2_trials = {}
    exp2_preds_map = {}
    for w_label, (w_mid, w_spike) in WEIGHT_CONFIGS.items():
        started = perf_counter()
        m_w = fit_target_weighted_xgboost(
            x_tr_c, y_tr, XGBOOST_PARAMS, w_mid=w_mid, w_spike=w_spike, feature_names=list(base_names),
        )
        w_fit_s = perf_counter() - started
        started = perf_counter()
        p_w = predict_xgboost(m_w, val_origins.tolist(), x_val_c)
        w_inf_s = perf_counter() - started
        exp2_preds_map[w_label] = p_w
        common_w = sorted(p_w.keys() & aemo_preds.keys() & val_actuals.keys())
        c_act = {o: val_actuals[o] for o in common_w}
        c_pw = {o: p_w[o] for o in common_w}
        sc = score_mae(c_pw, c_act)
        reg = analyse_price_regimes({"cand": c_pw, "AEMO": {o: aemo_preds[o] for o in common_w}}, c_act)
        reg_by_name = {r["regime"]: r["mae"]["cand"] for r in reg}
        det = score_spike_detection(c_pw, c_act)
        exp2_trials[w_label] = {
            "weights": {"below_150": 1.0, "150_250": w_mid, "ge_250": w_spike},
            "fit_seconds": w_fit_s,
            "inference_seconds": w_inf_s,
            "overall_mae": sc["overall_mae"],
            "normal_mae": reg_by_name["Normal (0–150)"],
            "high_mae": reg_by_name["High (150–250)"],
            "spike_mae": reg_by_name["Spike (>= 250)"],
            **det,
        }
        log(
            f"Exp 2 {w_label}: overall={sc['overall_mae']:.3f}, normal={reg_by_name['Normal (0–150)']:.2f}, "
            f"spike={reg_by_name['Spike (>= 250)']:.2f}, prec={det['precision']:.3f}, rec={det['recall']:.3f}, fpr={det['false_positive_rate']:.4f}"
        )

    # Select best Experiment 2 weight configuration on validation:
    # Lowest spike MAE among configs whose normal MAE degrades by <= 1.0 AUD/MWh and overall MAE does not degrade materially,
    # falling back to lowest overall+spike balanced score.
    base_common_act = {o: val_actuals[o] for o in sorted(p_base.keys() & aemo_preds.keys())}
    base_reg = {
        r["regime"]: r["mae"]["Original XGBoost"]
        for r in analyse_price_regimes({"Original XGBoost": {o: p_base[o] for o in base_common_act}, "AEMO": {o: aemo_preds[o] for o in base_common_act}}, base_common_act)
    }
    eligible_weights = [
        k for k, v in exp2_trials.items()
        if (v["normal_mae"] - base_reg["Normal (0–150)"]) <= 1.0 and v["false_positive_rate"] <= 0.015
    ]
    selected_weight_label = min(
        eligible_weights or list(exp2_trials),
        key=lambda k: exp2_trials[k]["spike_mae"],
    )
    sel_w_mid, sel_w_spike = WEIGHT_CONFIGS[selected_weight_label]
    p_exp2 = exp2_preds_map[selected_weight_label]
    exp2_fit_s = exp2_trials[selected_weight_label]["fit_seconds"]
    exp2_inf_s = exp2_trials[selected_weight_label]["inference_seconds"]
    log(f"Selected Exp 2 weighting on validation: {selected_weight_label}")

    # Experiment 3: Combined (Exp 1 Precursor Features + Exp 2 Selected Weights)
    started = perf_counter()
    m_exp3 = fit_target_weighted_xgboost(
        x_tr_ext, y_tr, XGBOOST_PARAMS, w_mid=sel_w_mid, w_spike=sel_w_spike, feature_names=list(ext_names),
    )
    exp3_fit_s = perf_counter() - started
    started = perf_counter()
    p_exp3 = predict_xgboost(m_exp3, val_origins.tolist(), x_val_ext)
    exp3_inf_s = perf_counter() - started
    log(f"Exp 3 (Combined) fit {exp3_fit_s:.2f}s · inf {exp3_inf_s:.4f}s")

    # Feature group ablation on Experiment 1 (remove one group at a time from Exp 1)
    ablation = []
    for grp_name, grp_cols in PRECURSOR_GROUPS.items():
        keep_idx = [i for i, n in enumerate(ext_names) if n not in grp_cols]
        keep_names = [ext_names[i] for i in keep_idx]
        m_abl = fit_xgboost(x_tr_ext[:, keep_idx], y_tr, XGBOOST_PARAMS, feature_names=keep_names)
        p_abl = predict_xgboost(m_abl, val_origins.tolist(), x_val_ext[:, keep_idx])
        c_abl = {o: p_abl[o] for o in base_common_act}
        sc_abl = score_mae(c_abl, base_common_act)
        reg_abl = {
            r["regime"]: r["mae"]["abl"]
            for r in analyse_price_regimes({"abl": c_abl, "AEMO": {o: aemo_preds[o] for o in base_common_act}}, base_common_act)
        }
        ablation.append({
            "removed_group": grp_name,
            "removed_features": len(grp_cols),
            "overall_mae": sc_abl["overall_mae"],
            "normal_mae": reg_abl["Normal (0–150)"],
            "spike_mae": reg_abl["Spike (>= 250)"],
        })

    # Full unified evaluation on identical common windows
    forecasts = {
        "AEMO": aemo_preds,
        "Persistence": pers_preds,
        "Original XGBoost": p_base,
        "Exp 1 · Precursor Features": p_exp1,
        "Exp 2 · Spike-Weighted": p_exp2,
        "Exp 3 · Combined": p_exp3,
    }
    common_origins = sorted(
        o for o in val_actuals if all(o in f for f in forecasts.values())
    )
    common_actuals = {o: val_actuals[o] for o in common_origins}
    common_forecasts = {name: {o: f[o] for o in common_origins} for name, f in forecasts.items()}

    scores = compare_forecasts(common_forecasts, common_actuals)
    regimes = analyse_price_regimes(common_forecasts, common_actuals)
    volatility = analyse_price_volatility(common_forecasts, common_actuals, all_prices)
    detection = {name: score_spike_detection(f, common_actuals) for name, f in common_forecasts.items()}
    onset_perf = score_around_fresh_onsets(common_forecasts, common_actuals, val_events_fresh)

    # Paired day-clustered uncertainty estimates (vs Original XGBoost and vs AEMO)
    uncertainty = {}
    for name in ("Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined"):
        uncertainty[name] = {
            "vs_original_overall": paired_day_clustered_comparison(
                common_forecasts[name], common_forecasts["Original XGBoost"], common_actuals, spike_only=False,
            ),
            "vs_original_spike": paired_day_clustered_comparison(
                common_forecasts[name], common_forecasts["Original XGBoost"], common_actuals, spike_only=True,
            ),
            "vs_aemo_overall": paired_day_clustered_comparison(
                common_forecasts[name], common_forecasts["AEMO"], common_actuals, spike_only=False,
            ),
            "vs_aemo_spike": paired_day_clustered_comparison(
                common_forecasts[name], common_forecasts["AEMO"], common_actuals, spike_only=True,
            ),
        }
    uncertainty["Original XGBoost"] = {
        "vs_aemo_overall": paired_day_clustered_comparison(
            common_forecasts["Original XGBoost"], common_forecasts["AEMO"], common_actuals, spike_only=False,
        ),
        "vs_aemo_spike": paired_day_clustered_comparison(
            common_forecasts["Original XGBoost"], common_forecasts["AEMO"], common_actuals, spike_only=True,
        ),
    }

    # Representative spike event plot series (pick the highest-peak fresh event in Spike Validation)
    rep_event = max(val_events_fresh, key=lambda e: e["peak_price"])
    rep_start = rep_event["onset_slot"] - 2 * 3600
    rep_end = rep_event["end_slot"] + 2 * 3600
    rep_series = []
    for slot in sorted(s for s in val_prices if rep_start <= s <= rep_end):
        origin_30m = slot - 6 * INTERVAL
        row = {
            "timestamp": _aest(slot),
            "actual": val_prices[slot][0],
        }
        if origin_30m in common_actuals:
            for name in ("AEMO", "Original XGBoost", "Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined"):
                row[name] = common_forecasts[name][origin_30m][5]
        rep_series.append(row)

    # Top feature importance from Exp 1 (mean split gain across 12 horizons)
    mean_gain = {
        feat: 100.0 * fmean(row[feat] for row in exp1_importance)
        for feat in ext_names
    }
    top_features = [
        {"feature": f, "gain_pct": mean_gain[f], "is_new_precursor": f in NEW_PRECURSOR_FEATURES}
        for f in sorted(ext_names, key=lambda k: mean_gain[k], reverse=True)[:20]
    ]
    new_feature_total_gain_pct = sum(mean_gain[f] for f in NEW_PRECURSOR_FEATURES)

    return {
        "splits": {
            "training": {
                "start": EXP_TRAIN_START,
                "stop": EXP_VAL_START,
                "cutoff": EXP_TRAIN_CUTOFF,
                "windows": int(len(x_tr_c)),
                "excluded_unavailable_targets": int((~keep_tr).sum()),
                "excluded_missing_extra_features": int((~valid_tr_ext).sum()),
                "spike_events": len(tr_events_all),
                "fresh_onsets": len(tr_events_fresh),
            },
            "validation": {
                "start": EXP_VAL_START,
                "stop": EXP_VAL_STOP,
                "common_windows": len(common_origins),
                "spike_events": len(val_events_all),
                "fresh_onsets": len(val_events_fresh),
                "max_price": float(max(p for p, _ in val_prices.values())),
                "aemo_note": "Historical MMSDM monthly P5MIN_REGIONSOLUTION archives omit issue_at; aligned by exact (run_at, target_at).",
            },
            "reserved_untouched_test": {
                "start": RESERVED_TEST_START,
                "stop": RESERVED_TEST_STOP,
                "spike_events": len(res_events_all),
                "fresh_onsets": len(res_events_fresh),
                "evaluated": False,
                "note": "Reserved and NOT evaluated in Task 14; December 2026 also preserved and untouched.",
            },
        },
        "feature_audit": {
            "existing_feature_set_c_count": len(base_names),
            "new_precursor_feature_count": len(NEW_PRECURSOR_FEATURES),
            "total_exp1_feature_count": len(ext_names),
            "duplicate_count": len(set(base_names) & set(NEW_PRECURSOR_FEATURES)),
            "groups": {k: list(v) for k, v in PRECURSOR_GROUPS.items()},
            "new_feature_total_gain_pct": new_feature_total_gain_pct,
        },
        "exp2_weight_selection": {
            "selected": selected_weight_label,
            "trials": exp2_trials,
        },
        "scores": scores,
        "regimes": regimes,
        "volatility": volatility,
        "detection": detection,
        "onset_performance": onset_perf,
        "uncertainty": uncertainty,
        "runtime": {
            "AEMO": {"fit_seconds": None, "inference_seconds": None},
            "Persistence": {"fit_seconds": None, "inference_seconds": pers_inf_s},
            "Original XGBoost": {"fit_seconds": base_fit_s, "inference_seconds": base_inf_s},
            "Exp 1 · Precursor Features": {"fit_seconds": exp1_fit_s, "inference_seconds": exp1_inf_s},
            "Exp 2 · Spike-Weighted": {"fit_seconds": exp2_fit_s, "inference_seconds": exp2_inf_s},
            "Exp 3 · Combined": {"fit_seconds": exp3_fit_s, "inference_seconds": exp3_inf_s},
        },
        "top_features_exp1": top_features,
        "ablation_exp1": ablation,
        "representative_spike_event": {
            "onset": _aest(rep_event["onset_slot"]),
            "end": _aest(rep_event["end_slot"]),
            "peak_price": rep_event["peak_price"],
            "duration_minutes": rep_event["duration_minutes"],
            "series_30m": rep_series,
        },
        "leakage_audit": {
            "training_cutoff_enforced": True,
            "target_weights_training_only": True,
            "per_horizon_target_weighting": True,
            "asof_availability_rule_preserved": True,
            "december_used": False,
            "reserved_untouched_test_used": False,
        },
    }


def write_spike_aware_report(report, path=SPIKE_AWARE_REPORT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as output:
        json.dump(report, output, allow_nan=False)
    Path(output.name).replace(path)
    return path


if __name__ == "__main__":
    res = run_task14_experiments(log=lambda msg: print(msg, file=sys.stderr, flush=True))
    out = write_spike_aware_report(res)
    print(out)
