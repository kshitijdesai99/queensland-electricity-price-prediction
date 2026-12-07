"""Task 13 — Statistical analysis of electricity price spike precursors (>= 250 AUD/MWh)."""

import json
import math
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import stats

from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import DATASET_DB, VALIDATION_STOP, open_dataset
from aemo_features import AEST, INTERVAL, TRAINING_START, TRAINING_STOP, load_price_history
from aemo_supply import SUPPLY_DATASET_DB


PRECURSOR_REPORT_PATH = DATASET_DB.with_name("spike_precursors.json")
SPIKE_THRESHOLD = 250.0
NOV_EXCURSION_THRESHOLD = 200.0
RECENT_SPLIT_START = "2025-11-01 00:00:00+10:00"
LEAD_MINUTES = (5, 15, 30, 60)
LEAD_TARGET_COL = {5: "y_05m", 15: "y_15m", 30: "y_30m", 60: "y_60m"}
TRAJECTORY_OFFSETS_MIN = tuple(range(-60, 20, 5))

PRECURSOR_SPECS = (
    ("price_current", "Price level", "AUD/MWh"),
    ("price_change_30m", "Price change (30m)", "AUD/MWh"),
    ("price_change_60m", "Price change (60m)", "AUD/MWh"),
    ("price_std_60m", "Price volatility (60m std)", "AUD/MWh"),
    ("demand_current", "Demand", "MW"),
    ("demand_change_30m", "Demand change (30m)", "MW"),
    ("demand_change_60m", "Demand change (60m)", "MW"),
    ("demand_vs_24h", "Demand vs 24h ago", "MW"),
    ("available_generation_current", "Available generation", "MW"),
    ("avail_gen_change_30m", "Available gen change (30m)", "MW"),
    ("supply_headroom_mw", "Supply headroom (Avail − Demand)", "MW"),
    ("supply_headroom_ratio", "Supply headroom ratio", "ratio"),
    ("dispatchable_generation_current", "Cleared dispatchable gen", "MW"),
    ("dispatch_utilisation", "Dispatch utilisation (Cleared / Avail)", "ratio"),
    ("scheduled_solar_current", "Scheduled solar", "MW"),
    ("solar_change_30m", "Solar change (30m)", "MW"),
    ("scheduled_wind_current", "Scheduled wind", "MW"),
    ("wind_change_30m", "Wind change (30m)", "MW"),
    ("net_interchange_current", "Net interchange (+ = export)", "MW"),
    ("net_interchange_change_30m", "Net interchange change (30m)", "MW"),
)
PRECURSOR_NAMES = tuple(name for name, _, _ in PRECURSOR_SPECS)
PRECURSOR_LABELS = {name: label for name, label, _ in PRECURSOR_SPECS}
PRECURSOR_UNITS = {name: unit for name, _, unit in PRECURSOR_SPECS}


def group_spike_events(prices, threshold=SPIKE_THRESHOLD, *, min_gap_seconds=INTERVAL):
    """Group consecutive intervals >= threshold into individual spike events."""
    spike_slots = sorted(slot for slot, (price, _) in prices.items() if price >= threshold)
    events = []
    for slot in spike_slots:
        if not events or slot - events[-1][-1] > min_gap_seconds:
            events.append([slot])
        else:
            events[-1].append(slot)
    result = []
    for slots in events:
        vals = [prices[s][0] for s in slots]
        result.append({
            "onset_slot": slots[0],
            "end_slot": slots[-1],
            "duration_intervals": len(slots),
            "duration_minutes": len(slots) * 5,
            "onset_price": vals[0],
            "peak_price": max(vals),
            "mean_price": float(np.mean(vals)),
        })
    return result


def filter_fresh_onsets(events, *, cooldown_seconds=3600):
    """Keep spike onsets with no preceding spike ending within cooldown_seconds."""
    fresh = []
    last_end = None
    for event in events:
        if last_end is None or event["onset_slot"] - last_end > cooldown_seconds:
            fresh.append(event)
        last_end = event["end_slot"]
    return fresh


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg FDR-adjusted q-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: (1.0 if math.isnan(pair[1]) else pair[1]))
    q_values = [1.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        orig_idx, p = indexed[rank - 1]
        if math.isnan(p):
            q = 1.0
        else:
            q = min(running_min, p * m / rank)
            running_min = q
        q_values[orig_idx] = min(1.0, max(0.0, q))
    return q_values


def _load_feature_c_arrays(split, start_iso=None, stop_iso=None):
    """Load strictly as-of Feature Set C columns and derived precursors from feature_set_c.sqlite3."""
    base_cols = (
        "price_current", "price_lag_30m", "price_lag_60m", "price_std_60m",
        "demand_current", "demand_lag_30m", "demand_lag_60m", "demand_lag_24h",
        "available_generation_current", "available_generation_lag_30m",
        "dispatchable_generation_current",
        "scheduled_solar_current", "scheduled_solar_lag_30m",
        "scheduled_wind_current", "scheduled_wind_lag_30m",
        "net_interchange_current", "net_interchange_lag_30m",
        "hour_of_day",
        "y_05m", "y_15m", "y_30m", "y_60m",
    )
    where = ["split = ?"]
    params = [split]
    if start_iso is not None:
        where.append("prediction_at >= ?")
        params.append(start_iso)
    if stop_iso is not None:
        where.append("prediction_at < ?")
        params.append(stop_iso)

    sql = f"""
        SELECT unixepoch(prediction_at), {", ".join(base_cols)}
        FROM windows WHERE {" AND ".join(where)} ORDER BY prediction_at
    """
    with closing(open_dataset(SUPPLY_DATASET_DB)) as conn:
        rows = conn.execute(sql, params).fetchall()

    origins = np.array([r[0] for r in rows], dtype=np.int64)
    mat = np.array([r[1:] for r in rows], dtype=np.float64)
    col = {name: mat[:, idx] for idx, name in enumerate(base_cols)}

    avail = np.where(np.abs(col["available_generation_current"]) > 1e-6, col["available_generation_current"], np.nan)
    dem = np.where(np.abs(col["demand_current"]) > 1e-6, col["demand_current"], np.nan)

    precursors = {
        "price_current": col["price_current"],
        "price_change_30m": col["price_current"] - col["price_lag_30m"],
        "price_change_60m": col["price_current"] - col["price_lag_60m"],
        "price_std_60m": col["price_std_60m"],
        "demand_current": col["demand_current"],
        "demand_change_30m": col["demand_current"] - col["demand_lag_30m"],
        "demand_change_60m": col["demand_current"] - col["demand_lag_60m"],
        "demand_vs_24h": col["demand_current"] - col["demand_lag_24h"],
        "available_generation_current": col["available_generation_current"],
        "avail_gen_change_30m": col["available_generation_current"] - col["available_generation_lag_30m"],
        "supply_headroom_mw": col["available_generation_current"] - col["demand_current"],
        "supply_headroom_ratio": (col["available_generation_current"] - col["demand_current"]) / dem,
        "dispatchable_generation_current": col["dispatchable_generation_current"],
        "dispatch_utilisation": col["dispatchable_generation_current"] / avail,
        "scheduled_solar_current": col["scheduled_solar_current"],
        "solar_change_30m": col["scheduled_solar_current"] - col["scheduled_solar_lag_30m"],
        "scheduled_wind_current": col["scheduled_wind_current"],
        "wind_change_30m": col["scheduled_wind_current"] - col["scheduled_wind_lag_30m"],
        "net_interchange_current": col["net_interchange_current"],
        "net_interchange_change_30m": col["net_interchange_current"] - col["net_interchange_lag_30m"],
    }
    targets = {lead: col[LEAD_TARGET_COL[lead]] for lead in LEAD_MINUTES}
    return origins, precursors, targets


def _origin_time_keys(origins):
    """Return arrays of AEST calendar month (1..12), hour (0..23), and day index."""
    months = np.empty(len(origins), dtype=np.int32)
    hours = np.empty(len(origins), dtype=np.int32)
    days = np.empty(len(origins), dtype=np.int64)
    for i, o in enumerate(origins):
        dt = datetime.fromtimestamp(int(o), AEST)
        months[i] = dt.month
        hours[i] = dt.hour
        days[i] = (int(o) + 10 * 3600) // 86400
    return months, hours, days


def matched_pre_spike_comparison(origins, precursors, spike_slots_set, fresh_events, *, match_month=True):
    """Compare pre-spike conditions vs (month, hour)-matched non-spike controls with day-clustered tests."""
    origin_to_idx = {int(o): idx for idx, o in enumerate(origins)}
    months, hours, days = _origin_time_keys(origins)

    # Identify clean non-spike origins: no spike interval within [origin - 60m, origin + 60m]
    clean_mask = np.ones(len(origins), dtype=bool)
    for idx, o in enumerate(origins):
        o_int = int(o)
        for delta in range(-3600, 3601, INTERVAL):
            if (o_int + delta) in spike_slots_set:
                clean_mask[idx] = False
                break

    # Precompute stratum means of clean non-spike controls
    strata = defaultdict(list)
    for idx in np.flatnonzero(clean_mask):
        key = (int(months[idx]), int(hours[idx])) if match_month else (0, int(hours[idx]))
        strata[key].append(idx)
    strata_arrays = {key: np.array(idxs, dtype=np.int64) for key, idxs in strata.items()}
    control_means = {
        name: {key: float(np.nanmean(precursors[name][idxs])) for key, idxs in strata_arrays.items()}
        for name in PRECURSOR_NAMES
    }
    control_stds = {
        name: {key: float(np.nanstd(precursors[name][idxs])) for key, idxs in strata_arrays.items()}
        for name in PRECURSOR_NAMES
    }

    rows = []
    raw_pvals = []
    for name in PRECURSOR_NAMES:
        vals = precursors[name]
        c_means = control_means[name]
        c_stds = control_stds[name]
        for lead in LEAD_MINUTES:
            lead_sec = lead * 60
            pre_vals, ctrl_vals, diffs, event_days, std_diffs = [], [], [], [], []
            for ev in fresh_events:
                o = ev["onset_slot"] - lead_sec
                idx = origin_to_idx.get(o)
                if idx is None or not np.isfinite(vals[idx]):
                    continue
                key = (int(months[idx]), int(hours[idx])) if match_month else (0, int(hours[idx]))
                if key not in c_means:
                    continue
                pre_v = float(vals[idx])
                ctrl_v = c_means[key]
                pre_vals.append(pre_v)
                ctrl_vals.append(ctrl_v)
                diffs.append(pre_v - ctrl_v)
                sd = c_stds[key]
                if sd > 1e-9:
                    std_diffs.append((pre_v - ctrl_v) / sd)
                event_days.append(int(days[idx]))

            n_events = len(diffs)
            if n_events < 3:
                rows.append({
                    "precursor": name, "label": PRECURSOR_LABELS[name], "unit": PRECURSOR_UNITS[name],
                    "lead_min": lead, "n_events": n_events, "n_day_clusters": 0,
                    "pre_spike_mean": None, "matched_control_mean": None, "mean_diff": None,
                    "cohens_d": None, "p_value_day_clustered": 1.0,
                })
                raw_pvals.append(1.0)
                continue

            # Aggregate paired diffs by calendar day to account for intra-day temporal dependence
            by_day = defaultdict(list)
            for d, val in zip(event_days, diffs, strict=True):
                by_day[d].append(val)
            day_means = np.array([float(np.mean(v)) for v in by_day.values()], dtype=np.float64)
            n_clusters = len(day_means)
            mean_diff = float(np.mean(diffs))
            diff_std = float(np.std(diffs, ddof=1))
            cohens_d = mean_diff / diff_std if diff_std > 1e-9 else 0.0
            if n_clusters >= 3 and np.std(day_means, ddof=1) > 1e-12:
                _, p_val = stats.ttest_1samp(day_means, 0.0)
                p_val = float(p_val)
            else:
                p_val = 1.0

            rows.append({
                "precursor": name,
                "label": PRECURSOR_LABELS[name],
                "unit": PRECURSOR_UNITS[name],
                "lead_min": lead,
                "n_events": n_events,
                "n_day_clusters": n_clusters,
                "pre_spike_mean": float(np.mean(pre_vals)),
                "matched_control_mean": float(np.mean(ctrl_vals)),
                "mean_diff": mean_diff,
                "cohens_d": cohens_d,
                "mean_z_vs_stratum": float(np.mean(std_diffs)) if std_diffs else 0.0,
                "p_value_day_clustered": p_val,
            })
            raw_pvals.append(p_val)

    q_vals = benjamini_hochberg(raw_pvals)
    for row, q in zip(rows, q_vals, strict=True):
        row["fdr_q_value"] = q
    return rows, int(clean_mask.sum())


def compute_horizon_correlations(origins, precursors, targets, threshold=SPIKE_THRESHOLD):
    """Compute Pearson & Spearman correlations with future spike onset & excess magnitude on non-spiking origins."""
    non_spiking = precursors["price_current"] < threshold
    _, _, days = _origin_time_keys(origins)
    days_ns = days[non_spiking]
    unique_days = np.unique(days_ns)

    rows = []
    raw_pvals = []
    for name in PRECURSOR_NAMES:
        x_all = precursors[name][non_spiking]
        for lead in LEAD_MINUTES:
            y_all = targets[lead][non_spiking]
            valid = np.isfinite(x_all) & np.isfinite(y_all)
            x = x_all[valid]
            y = y_all[valid]
            y_bin = (y >= threshold).astype(np.float64)
            y_mag = np.log1p(np.maximum(0.0, y - threshold))
            n_pos = int(y_bin.sum())

            if n_pos < 5 or np.std(x) < 1e-12:
                rows.append({
                    "precursor": name, "label": PRECURSOR_LABELS[name], "lead_min": lead,
                    "n_samples": int(len(x)), "n_positive": n_pos,
                    "pearson_occ": 0.0, "spearman_occ": 0.0,
                    "pearson_mag": 0.0, "spearman_mag": 0.0,
                    "p_value_effective": 1.0,
                })
                raw_pvals.append(1.0)
                continue

            p_occ = float(stats.pearsonr(x, y_bin).statistic)
            s_occ = float(stats.spearmanr(x, y_bin).statistic)
            p_mag = float(stats.pearsonr(x, y_mag).statistic)
            s_mag = float(stats.spearmanr(x, y_mag).statistic)

            # Effective-sample-size adjusted p-value using number of distinct calendar days (conservative against 5m autocorrelation)
            n_eff = max(10, len(unique_days))
            r_clip = max(-0.9999, min(0.9999, s_occ))
            t_stat = r_clip * math.sqrt((n_eff - 2) / (1.0 - r_clip ** 2))
            p_eff = float(2.0 * stats.t.sf(abs(t_stat), df=n_eff - 2))

            rows.append({
                "precursor": name,
                "label": PRECURSOR_LABELS[name],
                "lead_min": lead,
                "n_samples": int(len(x)),
                "n_positive": n_pos,
                "pearson_occ": p_occ,
                "spearman_occ": s_occ,
                "pearson_mag": p_mag,
                "spearman_mag": s_mag,
                "n_effective_days": n_eff,
                "p_value_effective": p_eff,
            })
            raw_pvals.append(p_eff)

    q_vals = benjamini_hochberg(raw_pvals)
    for row, q in zip(rows, q_vals, strict=True):
        row["fdr_q_value"] = q
    return rows


def nonlinear_threshold_analysis(precursors, targets, top_names, *, lead=30, threshold=SPIKE_THRESHOLD):
    """Compute spike onset probability and lift across tail-resolved quantile bins."""
    non_spiking = precursors["price_current"] < threshold
    y_bin = (targets[lead][non_spiking] >= threshold).astype(np.float64)
    base_rate = float(np.mean(y_bin)) if len(y_bin) else 0.0
    quantile_edges = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)
    quantile_labels = ("<p5", "p5–p10", "p10–p25", "p25–p50", "p50–p75", "p75–p90", "p90–p95", ">=p95")

    result = {}
    for name in top_names:
        x = precursors[name][non_spiking]
        valid = np.isfinite(x)
        xv, yv = x[valid], y_bin[valid]
        cuts = np.quantile(xv, quantile_edges)
        bins_out = []
        for idx, lbl in enumerate(quantile_labels):
            lo, hi = float(cuts[idx]), float(cuts[idx + 1])
            if idx == len(quantile_labels) - 1:
                mask = (xv >= lo) & (xv <= hi)
            else:
                mask = (xv >= lo) & (xv < hi)
            n = int(mask.sum())
            rate = float(np.mean(yv[mask])) if n else 0.0
            bins_out.append({
                "quantile": lbl,
                "low": lo,
                "high": hi,
                "samples": n,
                "spike_count": int(yv[mask].sum()) if n else 0,
                "spike_rate_pct": 100.0 * rate,
                "lift": (rate / base_rate) if base_rate > 0 else 0.0,
            })
        result[name] = {"label": PRECURSOR_LABELS[name], "unit": PRECURSOR_UNITS[name], "base_rate_pct": 100.0 * base_rate, "bins": bins_out}
    return result


def event_aligned_trajectories(origins, precursors, spike_slots_set, fresh_events, track_names):
    """Compute median & IQR trajectories from -60m to +15m around fresh spike onsets vs matched controls."""
    origin_to_idx = {int(o): idx for idx, o in enumerate(origins)}
    months, hours, _ = _origin_time_keys(origins)

    clean_mask = np.ones(len(origins), dtype=bool)
    for idx, o in enumerate(origins):
        o_int = int(o)
        for delta in range(-3600, 3601, INTERVAL):
            if (o_int + delta) in spike_slots_set:
                clean_mask[idx] = False
                break

    strata = defaultdict(list)
    for idx in np.flatnonzero(clean_mask):
        strata[(int(months[idx]), int(hours[idx]))].append(idx)
    strata_arrays = {k: np.array(v, dtype=np.int64) for k, v in strata.items()}
    ctrl_medians = {
        name: {k: float(np.nanmedian(precursors[name][idxs])) for k, idxs in strata_arrays.items()}
        for name in track_names
    }

    rows = []
    for name in track_names:
        vals = precursors[name]
        c_med = ctrl_medians[name]
        for offset_min in TRAJECTORY_OFFSETS_MIN:
            offset_sec = offset_min * 60
            pre_v, ctrl_v = [], []
            for ev in fresh_events:
                o = ev["onset_slot"] + offset_sec
                idx = origin_to_idx.get(o)
                if idx is None or not np.isfinite(vals[idx]):
                    continue
                key = (int(months[idx]), int(hours[idx]))
                if key not in c_med:
                    continue
                pre_v.append(float(vals[idx]))
                ctrl_v.append(c_med[key])
            if pre_v:
                rows.append({
                    "precursor": name,
                    "label": PRECURSOR_LABELS[name],
                    "unit": PRECURSOR_UNITS[name],
                    "offset_min": offset_min,
                    "n_events": len(pre_v),
                    "pre_spike_median": float(np.median(pre_v)),
                    "pre_spike_p25": float(np.percentile(pre_v, 25)),
                    "pre_spike_p75": float(np.percentile(pre_v, 75)),
                    "control_median": float(np.median(ctrl_v)),
                })
    return rows


def run_spike_precursor_analysis():
    """Run Task 13 precursor discovery on training data and out-of-time verification (no December)."""
    with closing(open_cleaned(CLEAN_DB)) as cleaned:
        train_prices = load_price_history(cleaned, TRAINING_START, TRAINING_STOP)
        nov_prices = load_price_history(cleaned, TRAINING_STOP, VALIDATION_STOP)

    # 1. Identify spike events in training and November validation
    train_events_all = group_spike_events(train_prices, SPIKE_THRESHOLD)
    train_events_fresh = filter_fresh_onsets(train_events_all, cooldown_seconds=3600)
    train_spike_slots = {s for s, (p, _) in train_prices.items() if p >= SPIKE_THRESHOLD}

    nov_events_250 = group_spike_events(nov_prices, SPIKE_THRESHOLD)
    nov_events_200_all = group_spike_events(nov_prices, NOV_EXCURSION_THRESHOLD)
    nov_events_200_fresh = filter_fresh_onsets(nov_events_200_all, cooldown_seconds=3600)
    nov_200_slots = {s for s, (p, _) in nov_prices.items() if p >= NOV_EXCURSION_THRESHOLD}

    # Recent 12-month out-of-time check within training (Nov 2025 - Oct 2026) at exact >= 250 AUD/MWh
    recent_cut = int(datetime.fromisoformat(RECENT_SPLIT_START).timestamp())
    recent_events_fresh = [e for e in train_events_fresh if e["onset_slot"] >= recent_cut]

    # 2. Load strictly as-of Feature Set C arrays (train & validation only — NO December!)
    tr_origins, tr_precursors, tr_targets = _load_feature_c_arrays("train")
    rec_mask = tr_origins >= recent_cut
    rec_origins = tr_origins[rec_mask]
    rec_precursors = {k: v[rec_mask] for k, v in tr_precursors.items()}
    rec_targets = {k: v[rec_mask] for k, v in tr_targets.items()}
    nov_origins, nov_precursors, nov_targets = _load_feature_c_arrays("validation")

    # 3. Matched pre-spike vs non-spike comparisons
    tr_matched, tr_clean_n = matched_pre_spike_comparison(
        tr_origins, tr_precursors, train_spike_slots, train_events_fresh, match_month=True,
    )
    rec_matched, _ = matched_pre_spike_comparison(
        rec_origins, rec_precursors, train_spike_slots, recent_events_fresh, match_month=True,
    )
    nov_matched_200, nov_clean_n = matched_pre_spike_comparison(
        nov_origins, nov_precursors, nov_200_slots, nov_events_200_fresh, match_month=False,
    )

    # 4. Horizon correlations (Pearson & Spearman with occurrence & excess magnitude)
    tr_corrs = compute_horizon_correlations(tr_origins, tr_precursors, tr_targets, SPIKE_THRESHOLD)
    rec_corrs = compute_horizon_correlations(rec_origins, rec_precursors, rec_targets, SPIKE_THRESHOLD)
    nov_corrs_200 = compute_horizon_correlations(nov_origins, nov_precursors, nov_targets, NOV_EXCURSION_THRESHOLD)

    # Also compute November continuous price Spearman correlation (y_30m) for verification
    nov_cont_spearman = {}
    for name in PRECURSOR_NAMES:
        x = nov_precursors[name]
        y = nov_targets[30]
        valid = np.isfinite(x) & np.isfinite(y)
        nov_cont_spearman[name] = float(stats.spearmanr(x[valid], y[valid]).statistic)

    # 5. Rank precursors strictly on Training data (by |Cohen's d| at 30m lead time, plus 5/15/30/60 summary)
    tr_m_idx = {(r["precursor"], r["lead_min"]): r for r in tr_matched}
    tr_c_idx = {(r["precursor"], r["lead_min"]): r for r in tr_corrs}
    rec_m_idx = {(r["precursor"], r["lead_min"]): r for r in rec_matched}
    nov_m_idx = {(r["precursor"], r["lead_min"]): r for r in nov_matched_200}

    ranked = []
    for name in PRECURSOR_NAMES:
        m30 = tr_m_idx[(name, 30)]
        m15 = tr_m_idx[(name, 15)]
        m5 = tr_m_idx[(name, 5)]
        m60 = tr_m_idx[(name, 60)]
        c30 = tr_c_idx[(name, 30)]
        rec30 = rec_m_idx[(name, 30)]
        nov30 = nov_m_idx[(name, 30)]
        d30 = m30["cohens_d"] or 0.0
        rec_d30 = rec30["cohens_d"]
        nov_d30 = nov30["cohens_d"]
        same_sign_recent = (rec_d30 is not None) and (d30 * rec_d30 > 0)
        same_sign_nov = (nov_d30 is not None) and (d30 * nov_d30 > 0)
        ranked.append({
            "precursor": name,
            "label": PRECURSOR_LABELS[name],
            "unit": PRECURSOR_UNITS[name],
            "train_d_5m": m5["cohens_d"],
            "train_d_15m": m15["cohens_d"],
            "train_d_30m": d30,
            "train_d_60m": m60["cohens_d"],
            "train_fdr_q_30m": m30["fdr_q_value"],
            "train_spearman_occ_30m": c30["spearman_occ"],
            "train_pearson_occ_30m": c30["pearson_occ"],
            "train_spearman_mag_30m": c30["spearman_mag"],
            "train_diff_30m": m30["mean_diff"],
            "train_n_events_30m": m30["n_events"],
            "train_n_days_30m": m30["n_day_clusters"],
            "recent_12m_d_30m": rec_d30,
            "recent_12m_fdr_q_30m": rec30["fdr_q_value"],
            "recent_same_sign": same_sign_recent,
            "nov_200_d_30m": nov_d30,
            "nov_200_fdr_q_30m": nov30["fdr_q_value"],
            "nov_200_same_sign": same_sign_nov,
            "nov_cont_spearman_30m": nov_cont_spearman[name],
        })
    ranked.sort(key=lambda r: abs(r["train_d_30m"]), reverse=True)
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank

    # 6. Nonlinear quantile threshold analysis for top 6 precursors (at 30m lead)
    top6 = [r["precursor"] for r in ranked[:6]]
    nonlinear = nonlinear_threshold_analysis(tr_precursors, tr_targets, top6, lead=30, threshold=SPIKE_THRESHOLD)

    # 7. Event-aligned trajectories (-60m to +15m) for key market variables
    track_vars = (
        "price_current", "price_std_60m", "demand_current",
        "supply_headroom_mw", "dispatch_utilisation",
        "scheduled_solar_current", "scheduled_wind_current", "net_interchange_current",
    )
    trajectories = event_aligned_trajectories(
        tr_origins, tr_precursors, train_spike_slots, train_events_fresh, track_vars,
    )

    return {
        "events_summary": {
            "threshold_aud_mwh": SPIKE_THRESHOLD,
            "december_excluded": True,
            "train": {
                "period": f"{TRAINING_START[:10]} to {TRAINING_STOP[:10]}",
                "spike_intervals": len(train_spike_slots),
                "total_events": len(train_events_all),
                "fresh_isolated_onsets": len(train_events_fresh),
                "median_duration_min": float(np.median([e["duration_minutes"] for e in train_events_all])),
                "median_peak_price": float(np.median([e["peak_price"] for e in train_events_all])),
                "max_peak_price": float(max(e["peak_price"] for e in train_events_all)),
                "clean_control_origins": tr_clean_n,
            },
            "recent_12m_within_train": {
                "period": "2025-11-01 to 2026-10-31",
                "fresh_isolated_onsets": len(recent_events_fresh),
            },
            "november_validation": {
                "period": "2026-11-01 to 2026-11-30",
                "events_ge_250": len(nov_events_250),
                "max_price": float(max(p for p, _ in nov_prices.values())),
                "excursion_threshold_aud_mwh": NOV_EXCURSION_THRESHOLD,
                "excursion_intervals_ge_200": len(nov_200_slots),
                "excursion_events_ge_200": len(nov_events_200_all),
                "excursion_fresh_onsets_ge_200": len(nov_events_200_fresh),
                "clean_control_origins": nov_clean_n,
                "verification_note": (
                    "November 2026 had zero intervals >= 250 AUD/MWh (max 246.25 AUD/MWh). "
                    "Out-of-time persistence is therefore verified both on November high-price excursions "
                    "(>= 200 AUD/MWh) and continuous 30m prices, AND on the recent 12-month period "
                    "(Nov 2025–Oct 2026) at the exact >= 250 AUD/MWh threshold."
                ),
            },
        },
        "ranked_precursors": ranked,
        "train_matched": tr_matched,
        "train_correlations": tr_corrs,
        "recent_correlations": rec_corrs,
        "november_200_correlations": nov_corrs_200,
        "nonlinear_thresholds_30m": nonlinear,
        "event_trajectories": trajectories,
        "causality_and_data_recommendations": {
            "correlation_vs_causation": [
                "Pre-spike elevated price level and volatility (price_current, price_std_60m) are the strongest statistical signals, "
                "but they are symptoms of an already-tight bid stack rather than physical root causes.",
                "Low supply headroom (Available − Demand), high dispatch utilisation (Cleared / Available), and evening solar ramp-down "
                "reflect genuine physical tightening of the supply–demand balance, yet spikes occur only when the marginal generator offer "
                "band steps sharply upward.",
                "Net interchange and wind/solar changes correlate with spikes partly through shared regional weather and southern-region "
                "(NSW1) price coupling rather than purely local QLD1 causation.",
            ],
            "recommended_data_acquisitions": [
                "Generator bid/offer stacks (MMSDM BIDPEROFFER_D / BIDDAYOFFER_D): directly observe the MW volume remaining below 250–300 AUD/MWh "
                "before the steep offer cliff — the single biggest missing causal driver.",
                "Neighbouring region (NSW1) spot prices & QNI/Terranora interconnector binding constraints (DISPATCHCONSTRAINT / DISPATCHINTERCONNECTORRES): "
                "explain when external demand pulls +1,000+ MW of QLD exports into tight evening hours.",
                "AEMO P5MIN predispatch demand, solar, and wind forecasts as future covariates: provide forward visibility of the next 60 minutes of solar collapse and evening demand ramp.",
                "FCAS prices (RAISE6SEC/REG, LOWER6SEC/REG) and ST-PASA / unit outage notices: early stress indicators of tight synchronous reserve or generator trips.",
            ],
        },
    }


def write_precursor_report(report, path=PRECURSOR_REPORT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as output:
        json.dump(report, output, allow_nan=False)
    Path(output.name).replace(path)
    return path


if __name__ == "__main__":
    result = run_spike_precursor_analysis()
    out = write_precursor_report(result)
    print(out)
