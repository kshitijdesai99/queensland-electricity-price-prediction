"""Task 15 — Final locked Spike-Aware XGBoost evaluation on November & December 2026."""

import json
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from aemo_baseline import load_validation_aemo, load_validation_xy, predict_persistence
from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import (
    DATASET_DB,
    TEST_STOP,
    VALIDATION_STOP,
    iter_prepared_xy,
    open_dataset,
    prepared_feature_names,
)
from aemo_demand import load_demand_history
from aemo_error_analysis import analyse_price_regimes, analyse_price_volatility
from aemo_evaluation import align_forecasts, compare_forecasts
from aemo_feature_b_tabular import HISTORY_DAYS, SUPPLY_WORKER_REPORTS, XGBOOST_PARAMS
from aemo_feature_c import CHRONOS_REPORT as NOV_CHRONOS_REPORT
from aemo_features import (
    AEST,
    INTERVAL,
    TRAINING_STOP,
    load_price_history,
    target_slots,
)
from aemo_spike_aware import (
    NEW_PRECURSOR_FEATURES,
    build_precursor_feature_matrix,
    fit_target_weighted_xgboost,
    paired_day_clustered_comparison,
    score_spike_detection,
)
from aemo_supply import SUPPLY_DATASET_DB, load_supply_history
from aemo_test_evaluation import (
    CHRONOS_TEST_REPORT,
    REFIT_TRAIN_START,
    TEST_DATASET_DB,
    TEST_TRAINING_CUTOFF,
    XGBOOST_TEST_REPORT,
    improvement_over_aemo,
    load_combined_supply_history,
    load_test_aemo,
    load_test_xy,
    score_daily_mae,
    target_available_by_cutoff,
)
from aemo_xgboost import predict_xgboost


FINAL_EVAL_PATH = DATASET_DB.with_name("final_spike_aware_evaluation.json")

# Locked Experiment 3 configuration (no further feature selection or tuning)
LOCKED_W_MID = 1.5
LOCKED_W_SPIKE = 2.0
MODEL_ORDER = ("Persistence", "AEMO", "Original XGBoost C", "Spike-Aware XGBoost", "Chronos-2 C")

NOV_TRAIN_START = (datetime.fromisoformat(TRAINING_STOP) - timedelta(days=HISTORY_DAYS)).isoformat(sep=" ")
NOV_TRAIN_CUTOFF = (datetime.fromisoformat(TRAINING_STOP) - timedelta(seconds=INTERVAL)).isoformat(sep=" ")
NOV_WARMUP_START = (datetime.fromisoformat(NOV_TRAIN_START) - timedelta(days=2)).isoformat(sep=" ")
DEC_WARMUP_START = (datetime.fromisoformat(REFIT_TRAIN_START) - timedelta(days=2)).isoformat(sep=" ")


def _epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


def _load_cached_forecasts(path, key):
    payload = json.loads(path.read_text())
    return payload["report"][key], {
        int(origin): tuple(values) for origin, values in payload["forecasts"][key].items()
    }


def _evaluate_split(
    *, split_name, train_start, train_stop, train_cutoff, eval_start, eval_stop, warmup_start,
    dataset_path, train_split_name, eval_split_name, prices_all, demand, supply,
    orig_xgb_report, orig_xgb_preds, chronos_report, chronos_preds, aemo_rows,
    is_retrospective, log,
):
    """Train locked Spike-Aware XGBoost on 90-day history and run full cumulative comparison."""
    with closing(open_dataset(dataset_path)) as ds:
        base_names = prepared_feature_names(ds)
        tr_rows = list(iter_prepared_xy(ds, base_names, train_split_name, train_start, train_stop))
        ev_rows = list(iter_prepared_xy(ds, base_names, eval_split_name, eval_start, eval_stop))
        if eval_split_name == "validation":
            ev_inputs, ev_actuals_all = load_validation_xy(ds)
        else:
            ev_inputs, ev_actuals_all = load_test_xy(ds)

    cutoff_epoch = _epoch(train_cutoff)
    width = len(base_names)
    tr_origins_raw = np.array([r[0] for r in tr_rows], dtype=np.int64)
    tr_mat_raw = np.array([r[1:] for r in tr_rows], dtype=np.float32)
    keep_tr = np.array([
        target_available_by_cutoff(prices_all, target_slots(int(o)), cutoff_epoch)
        for o in tr_origins_raw
    ])
    tr_origins = tr_origins_raw[keep_tr]
    x_tr_c = tr_mat_raw[keep_tr, :width]
    y_tr = tr_mat_raw[keep_tr, width:]

    ev_origins = np.array([r[0] for r in ev_rows], dtype=np.int64)
    ev_mat = np.array([r[1:] for r in ev_rows], dtype=np.float32)
    x_ev_c = ev_mat[:, :width]

    ext_names, x_tr_ext, valid_tr = build_precursor_feature_matrix(base_names, x_tr_c, tr_origins, demand, supply)
    _, x_ev_ext, valid_ev = build_precursor_feature_matrix(base_names, x_ev_c, ev_origins, demand, supply)

    x_tr_ext = x_tr_ext[valid_tr]
    y_tr = y_tr[valid_tr]
    ev_origins_valid = ev_origins[valid_ev]
    x_ev_ext = x_ev_ext[valid_ev]

    log(
        f"{split_name}: training Spike-Aware XGBoost (59 features, weights 1/1.5/2) on "
        f"{len(x_tr_ext):,} windows (excluded {(~keep_tr).sum()} cutoff targets, {(~valid_tr).sum()} extra-feature skips)"
    )
    started = perf_counter()
    models = fit_target_weighted_xgboost(
        x_tr_ext, y_tr, XGBOOST_PARAMS,
        w_mid=LOCKED_W_MID, w_spike=LOCKED_W_SPIKE, feature_names=list(ext_names),
    )
    sa_fit_s = perf_counter() - started
    started = perf_counter()
    sa_preds = predict_xgboost(models, ev_origins_valid.tolist(), x_ev_ext)
    sa_inf_s = perf_counter() - started

    started = perf_counter()
    pers_preds = predict_persistence(ev_inputs)
    pers_inf_s = perf_counter() - started

    aligned = align_forecasts(chronos_preds, aemo_rows, ev_actuals_all)
    forecasts = {
        "Persistence": pers_preds,
        "AEMO": aligned["benchmark"],
        "Original XGBoost C": orig_xgb_preds,
        "Spike-Aware XGBoost": sa_preds,
        "Chronos-2 C": chronos_preds,
    }
    common_origins = sorted(
        o for o in ev_actuals_all if all(o in f for f in forecasts.values())
    )
    common_actuals = {o: ev_actuals_all[o] for o in common_origins}
    common_forecasts = {name: {o: f[o] for o in common_origins} for name, f in forecasts.items()}

    scores = compare_forecasts(common_forecasts, common_actuals)
    improvements = improvement_over_aemo(scores)
    regimes = analyse_price_regimes(common_forecasts, common_actuals)
    volatility = analyse_price_volatility(common_forecasts, common_actuals, prices_all)
    detection = {name: score_spike_detection(f, common_actuals) for name, f in common_forecasts.items()}
    daily = score_daily_mae(common_forecasts, common_actuals)

    uncertainty = {
        "vs_original_overall": paired_day_clustered_comparison(
            common_forecasts["Spike-Aware XGBoost"], common_forecasts["Original XGBoost C"],
            common_actuals, spike_only=False,
        ),
        "vs_chronos_overall": paired_day_clustered_comparison(
            common_forecasts["Spike-Aware XGBoost"], common_forecasts["Chronos-2 C"],
            common_actuals, spike_only=False,
        ),
        "vs_aemo_overall": paired_day_clustered_comparison(
            common_forecasts["Spike-Aware XGBoost"], common_forecasts["AEMO"],
            common_actuals, spike_only=False,
        ),
    }

    log(
        f"{split_name} ({len(common_origins):,} common windows): "
        + ", ".join(f"{m}={scores[m]['overall_mae']:.3f}" for m in MODEL_ORDER)
    )
    return {
        "split_name": split_name,
        "evaluation_type": "retrospective" if is_retrospective else "validation",
        "period": {"train_start": train_start, "train_stop": train_stop, "train_cutoff": train_cutoff, "eval_start": eval_start, "eval_stop": eval_stop},
        "training_windows": int(len(x_tr_ext)),
        "excluded_unavailable_targets": int((~keep_tr).sum()),
        "excluded_missing_extra_features_train": int((~valid_tr).sum()),
        "excluded_missing_extra_features_eval": int((~valid_ev).sum()),
        "common_windows": len(common_origins),
        "scores": scores,
        "improvement_vs_aemo_pct": improvements,
        "regimes": regimes,
        "volatility": volatility,
        "detection": detection,
        "daily": daily,
        "uncertainty": uncertainty,
        "runtime": {
            "Persistence": {"fit_seconds": None, "inference_seconds": pers_inf_s},
            "AEMO": {"fit_seconds": None, "inference_seconds": None},
            "Original XGBoost C": {
                "fit_seconds": orig_xgb_report["fit_seconds"],
                "inference_seconds": orig_xgb_report["inference_seconds"],
            },
            "Spike-Aware XGBoost": {
                "fit_seconds": sa_fit_s,
                "inference_seconds": sa_inf_s,
            },
            "Chronos-2 C": {
                "fit_seconds": 0.0,
                "inference_seconds": chronos_report["inference_seconds"],
            },
        },
    }


def run_final_spike_aware_evaluation(log=print):
    """Evaluate locked Experiment 3 on November 2026 and retrospective December 2026."""
    # Load cached existing model forecasts (untouched)
    nov_xgb_rep, nov_xgb_preds = _load_cached_forecasts(SUPPLY_WORKER_REPORTS["xgboost"], "XGBoost C")
    nov_chr_rep, nov_chr_preds = _load_cached_forecasts(NOV_CHRONOS_REPORT, "Chronos-2 C")
    dec_xgb_rep, dec_xgb_preds = _load_cached_forecasts(XGBOOST_TEST_REPORT, "XGBoost C")
    dec_chr_rep, dec_chr_preds = _load_cached_forecasts(CHRONOS_TEST_REPORT, "Chronos-2 C")

    with closing(open_cleaned(CLEAN_DB)) as cleaned:
        nov_prices = load_price_history(cleaned, NOV_WARMUP_START, VALIDATION_STOP)
        nov_demand = load_demand_history(cleaned, NOV_WARMUP_START, VALIDATION_STOP)
        nov_aemo = load_validation_aemo(cleaned).fetchall()

        dec_prices = load_price_history(cleaned, DEC_WARMUP_START, TEST_STOP)
        dec_demand = load_demand_history(cleaned, DEC_WARMUP_START, TEST_STOP)
        dec_aemo = load_test_aemo(cleaned).fetchall()

    nov_supply = load_supply_history(NOV_WARMUP_START, VALIDATION_STOP)
    dec_supply = load_combined_supply_history(DEC_WARMUP_START, TEST_STOP)

    november = _evaluate_split(
        split_name="November 2026",
        train_start=NOV_TRAIN_START,
        train_stop=TRAINING_STOP,
        train_cutoff=NOV_TRAIN_CUTOFF,
        eval_start=TRAINING_STOP,
        eval_stop=VALIDATION_STOP,
        warmup_start=NOV_WARMUP_START,
        dataset_path=SUPPLY_DATASET_DB,
        train_split_name="train",
        eval_split_name="validation",
        prices_all=nov_prices,
        demand=nov_demand,
        supply=nov_supply,
        orig_xgb_report=nov_xgb_rep,
        orig_xgb_preds=nov_xgb_preds,
        chronos_report=nov_chr_rep,
        chronos_preds=nov_chr_preds,
        aemo_rows=nov_aemo,
        is_retrospective=False,
        log=log,
    )

    december = _evaluate_split(
        split_name="December 2026 (Retrospective)",
        train_start=REFIT_TRAIN_START,
        train_stop=VALIDATION_STOP,
        train_cutoff=TEST_TRAINING_CUTOFF,
        eval_start=VALIDATION_STOP,
        eval_stop=TEST_STOP,
        warmup_start=DEC_WARMUP_START,
        dataset_path=TEST_DATASET_DB,
        train_split_name="train",
        eval_split_name="test",
        prices_all=dec_prices,
        demand=dec_demand,
        supply=dec_supply,
        orig_xgb_report=dec_xgb_rep,
        orig_xgb_preds=dec_xgb_preds,
        chronos_report=dec_chr_rep,
        chronos_preds=dec_chr_preds,
        aemo_rows=dec_aemo,
        is_retrospective=True,
        log=log,
    )

    return {
        "locked_config": {
            "source_experiment": "Task 14 Experiment 3 (Combined)",
            "feature_count": 31 + len(NEW_PRECURSOR_FEATURES),
            "sample_weights": {"below_150": 1.0, "150_250": LOCKED_W_MID, "ge_250": LOCKED_W_SPIKE},
            "hyperparameters": dict(XGBOOST_PARAMS),
            "horizon_models": 12,
            "history_days": HISTORY_DAYS,
            "additional_tuning": False,
        },
        "retrospective_disclosure": (
            "December 2026 is a retrospective evaluation for Spike-Aware XGBoost because Task 12's "
            "December error analysis motivated the Task 13–14 spike-awareness investigation, even though "
            "feature design and weight selection were performed strictly on historical Aug–Nov 2025 data "
            "without touching December."
        ),
        "november": november,
        "december": december,
        "remaining_weaknesses_and_limitations": [
            "December 2026 is retrospective for Spike-Aware XGBoost; true prospective confirmation requires evaluating on a fresh future period or the still-untouched Aug–Oct 2026 holdout.",
            "Five-minute horizon lag remains structural: under the 300 s LASTCHANGED availability buffer, all ML models miss the interval ending at origin and lack AEMO's live NEMDE bid-stack and SCADA visibility.",
            "In extreme spike intervals (>= 250 AUD/MWh), historical-only models still under-predict sharp onset magnitude without generator bid/offer stack data (BIDPEROFFER_D) or neighbouring NSW1 prices.",
            "Spike-aware target weighting introduces a small trade-off in negative/calm regimes compared with unweighted models, and November 2026 contained zero >= 250 AUD/MWh spikes to test spike recall.",
        ],
    }


def write_final_eval_report(report, path=FINAL_EVAL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as output:
        json.dump(report, output, allow_nan=False)
    Path(output.name).replace(path)
    return path


if __name__ == "__main__":
    res = run_final_spike_aware_evaluation(log=lambda msg: print(msg, file=sys.stderr, flush=True))
    out = write_final_eval_report(res)
    print(out)
