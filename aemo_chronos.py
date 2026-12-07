"""Compare rolling zero-shot Chronos contexts on November validation."""

import json
import resource
import sys
from contextlib import closing
from datetime import datetime
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from aemo_baseline import load_validation_aemo, load_validation_xy
from aemo_cleaning import CLEAN_DB, open_cleaned
from aemo_dataset import DATASET_DB, VALIDATION_STOP, open_dataset
from aemo_evaluation import align_forecasts, score_mae
from aemo_features import AEST, HORIZON, HOUR, INTERVAL, TRAINING_STOP, load_price_history, price_grid, target_slots
from aemo_tabpfn import REPORT_PATH as BASELINE_REPORT


CHECKPOINT = "amazon/chronos-bolt-small"
REVISION = "772f3d25d38aec6d914c8949dab4462e2d46f5d8"
CONTEXT_HOURS = (6, 24, 7 * 24)
BATCH_SIZE = 128
REPORT_PATH = DATASET_DB.with_name("chronos_validation.json")
GIB = 1024 ** 3


def asof_contexts(values, ready_at, start, origins, length):
    """Build rolling contexts ending at each cutoff with unavailable slots masked."""
    cutoffs = np.asarray(origins, dtype=np.int64)
    offsets, remainder = np.divmod(cutoffs - start, INTERVAL)
    window_starts = offsets - length + 1
    if length < 1 or len(ready_at) != len(values) or np.any(remainder):
        raise ValueError("Expected aligned price and availability grids and five-minute cutoffs")
    if np.any(window_starts < 0) or np.any(offsets >= len(values)):
        raise ValueError("The price grid does not cover the requested contexts")
    prices = sliding_window_view(values, length)[window_starts]
    available = sliding_window_view(ready_at, length)[window_starts] <= cutoffs[:, None]
    return np.where(available, prices, np.nan).astype(np.float32)


def predict_chronos(pipeline, values, ready_at, start, origins, length, *, sample_memory, log):
    """Forecast independent windows in bounded batches using the 0.5 quantile."""
    import torch

    predictions = {}
    masked_slots = 0
    peak_bytes = 0
    started = perf_counter()
    for offset in range(0, len(origins), BATCH_SIZE):
        cutoffs = origins[offset:offset + BATCH_SIZE]
        contexts = asof_contexts(values, ready_at, start, cutoffs, length)
        missing = np.isnan(contexts)
        masked_slots += int(missing.sum())
        eligible = ~missing.all(axis=1)
        if not eligible.any():
            continue
        with torch.inference_mode():
            quantiles, _ = pipeline.predict_quantiles(
                torch.from_numpy(contexts[eligible]), prediction_length=HORIZON, quantile_levels=[0.5],
            )
        matrix = quantiles[:, :, 0].cpu().numpy()
        if matrix.shape != (int(eligible.sum()), HORIZON) or not np.isfinite(matrix).all():
            raise ValueError("Chronos returned an incomplete or nonfinite forecast batch")
        predictions.update(zip(cutoffs[eligible].tolist(), map(tuple, matrix.tolist()), strict=True))
        peak_bytes = max(peak_bytes, sample_memory())
        if (offset // BATCH_SIZE + 1) % 16 == 0:
            log(f"{length:,} slots · {min(offset + BATCH_SIZE, len(origins)):,}/{len(origins):,} windows")
    elapsed = perf_counter() - started
    return predictions, elapsed, peak_bytes / GIB, masked_slots


def _load_baseline():
    if not BASELINE_REPORT.exists() or BASELINE_REPORT.stat().st_mtime_ns < max(
        CLEAN_DB.stat().st_mtime_ns, DATASET_DB.stat().st_mtime_ns,
    ):
        raise ValueError("The November baseline report must match the current data. Run aemo_tabpfn.py.")
    return json.loads(BASELINE_REPORT.read_text())


def compare_with_baselines(predictions, actuals, prepared_actuals, benchmark_rows, baseline):
    """Reuse the earlier scores after verifying their exact matched November windows."""
    def epoch(stamp):
        return int(datetime.fromisoformat(stamp).timestamp())

    unavailable = {epoch(stamp) for stamp in baseline["unavailable_inputs"]}
    unmatched = {epoch(row["prediction_at"]): row["reason"] for row in baseline["unmatched_aemo"]}
    covered_prepared = {origin: targets for origin, targets in actuals.items() if origin not in unavailable}
    paired = align_forecasts(predictions, benchmark_rows, actuals)
    common = {origin: actuals[origin] for origin in prepared_actuals if origin not in unmatched}
    if (
        len(actuals) != baseline["validation_windows"]
        or prepared_actuals != covered_prepared
        or not common.keys() <= paired["actuals"].keys()
        or any(paired["unmatched"].get(origin) != reason for origin, reason in unmatched.items()
               if origin in predictions)
        or len(paired["benchmark"].keys() & prepared_actuals.keys()) != len(common)
        or any(item["windows"] != len(common) for item in baseline["comparison"].values())
    ):
        raise ValueError("Chronos and the saved baselines do not share the same matched November windows")
    aemo = score_mae({origin: paired["benchmark"][origin] for origin in common}, common)
    reference = baseline["comparison"]["AEMO"]
    if not all(
        isclose(current, previous, abs_tol=1e-9)
        for current, previous in zip(aemo["mae_by_horizon"], reference["mae_by_horizon"], strict=True)
    ):
        raise ValueError("The AEMO scores differ from the saved November comparison")
    return {
        "Chronos": score_mae({origin: predictions[origin] for origin in common}, common),
        **baseline["comparison"], "AEMO": aemo,
    }


def evaluate_chronos_validation(log=lambda message: None):
    """Select the context by November MAE and score the six forecasts on common origins."""
    import torch
    from chronos import BaseChronosPipeline, __version__

    baseline = _load_baseline()
    context_sizes = [hours * HOUR // INTERVAL for hours in CONTEXT_HOURS]
    start_validation = int(datetime.fromisoformat(TRAINING_STOP).timestamp()) - INTERVAL
    stop_validation = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    candidates = range(start_validation, stop_validation - HORIZON * INTERVAL, INTERVAL)
    first = start_validation - (max(context_sizes) - 1) * INTERVAL
    with closing(open_cleaned()) as cleaned:
        prices = load_price_history(cleaned, datetime.fromtimestamp(first, AEST).isoformat(sep=" "), VALIDATION_STOP)
        benchmark_rows = list(load_validation_aemo(cleaned))
    actuals = {
        origin: tuple(prices[target][0] for target in target_slots(origin))
        for origin in candidates if all(target in prices for target in target_slots(origin))
    }
    origins = np.fromiter(actuals, dtype=np.int64)
    values, ready_at = price_grid(prices, first, max(actuals))
    with closing(open_dataset()) as dataset:
        _, prepared_actuals = load_validation_xy(dataset)

    if torch.cuda.is_available():
        device = "cuda"
        clear_cache = torch.cuda.empty_cache
        sample_memory = torch.cuda.memory_reserved
    elif torch.backends.mps.is_available():
        device = "mps"
        clear_cache = torch.mps.empty_cache
        sample_memory = torch.mps.driver_allocated_memory
    else:
        device = "cpu"
        clear_cache = sample_memory = lambda: 0
    pipeline = BaseChronosPipeline.from_pretrained(
        CHECKPOINT, revision=REVISION, device_map=device, dtype=torch.float32,
    )
    pipeline.model.eval().requires_grad_(False)
    if (
        pipeline.model_context_length < max(context_sizes)
        or pipeline.model_prediction_length < HORIZON
        or 0.5 not in pipeline.quantiles
    ):
        raise ValueError("The checkpoint does not support the requested contexts, horizon and median")

    trials = []
    selected = None
    best = {}
    for hours, length in zip(CONTEXT_HOURS, context_sizes, strict=True):
        clear_cache()
        predictions, elapsed, peak, missing = predict_chronos(
            pipeline, values, ready_at, first, origins, length, sample_memory=sample_memory, log=log,
        )
        # Require complete November coverage for comparable context selection on this snapshot.
        score = score_mae(predictions, actuals)
        trial = {
            "hours": hours, "context_slots": length, **score,
            "inference_seconds": elapsed, "masked_slots": missing,
            "masked_fraction": missing / (len(origins) * length),
            "peak_accelerator_gib": peak if device != "cpu" else None,
        }
        trials.append(trial)
        if selected is None or score["overall_mae"] < selected["overall_mae"]:
            selected, best = trial, predictions
        log(f"{length:,} slots complete · MAE {score['overall_mae']:.3f} · {elapsed:.2f} seconds")

    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {
        "checkpoint": CHECKPOINT, "revision": REVISION, "chronos_version": __version__,
        "torch_version": torch.__version__, "device": device, "batch_size": BATCH_SIZE,
        "context_limit": pipeline.model_context_length, "prediction_limit": pipeline.model_prediction_length,
        "peak_rss_gib": rss_bytes / GIB,
        "trials": trials, "selected": selected,
        "comparison": compare_with_baselines(best, actuals, prepared_actuals, benchmark_rows, baseline),
        "coverage": {"Chronos": len(best), **baseline["coverage"]},
        "validation_windows": len(origins),
        "unavailable_inputs": baseline["unavailable_inputs"], "unmatched_aemo": baseline["unmatched_aemo"],
    }


if __name__ == "__main__":
    report = evaluate_chronos_validation(log=lambda message: print(message, file=sys.stderr, flush=True))
    with NamedTemporaryFile(dir=REPORT_PATH.parent, delete=False, mode="w") as output:
        json.dump(report, output, indent=2)
    Path(output.name).replace(REPORT_PATH)
    print(REPORT_PATH)
