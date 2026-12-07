"""Compare November Chronos forecasts with and without historical demand."""

import json
import resource
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from aemo_chronos import BATCH_SIZE as BOLT_BATCH_SIZE
from aemo_chronos import CHECKPOINT as BOLT_CHECKPOINT
from aemo_chronos import REVISION as BOLT_REVISION
from aemo_chronos import GIB, asof_contexts, predict_chronos
from aemo_cleaning import open_cleaned
from aemo_dataset import DATASET_DB, VALIDATION_STOP
from aemo_evaluation import score_mae
from aemo_features import AEST, DAY, HORIZON, INTERVAL, TRAINING_STOP, load_price_history, price_grid, target_slots


CHECKPOINT = "amazon/chronos-2"
REVISION = "95a9710e2596287d08352589f42634fa5abdf0a7"
CONTEXT_SLOTS = 7 * DAY // INTERVAL
BATCH_WINDOWS = 64
REPORT_PATH = DATASET_DB.with_name("feature_b_chronos.json")


def predict_chronos2(pipeline, values, ready_at, start, origins, length, *, demand_grid=None,
                     sample_memory=lambda: 0, log=lambda message: None):
    """Use one Chronos-2 group per cutoff and pass demand as a past-only covariate."""
    covariate_grids = {"demand_mw": demand_grid} if demand_grid is not None else {}
    forecasts, elapsed, peak, masked_prices, masked_covariates = predict_chronos2_covariates(
        pipeline, values, ready_at, start, origins, length,
        covariate_grids=covariate_grids, sample_memory=sample_memory, log=log,
    )
    return forecasts, elapsed, peak, masked_prices, masked_covariates.get("demand_mw", 0)


def predict_chronos2_covariates(
    pipeline, values, ready_at, start, origins, length, *, covariate_grids, batch_windows=BATCH_WINDOWS,
    sample_memory=lambda: 0, log=lambda message: None,
):
    """Forecast independent price windows from as-of price and past-only covariates."""
    import torch

    predictions = {}
    masked_prices = peak_bytes = 0
    masked_covariates = dict.fromkeys(covariate_grids, 0)
    # Chronos-2 counts series, including covariates, in its batch size.
    batch_series = batch_windows * (1 + len(covariate_grids))
    log_step = max(256, 16 * batch_windows)
    started = perf_counter()
    for offset in range(0, len(origins), batch_windows):
        cutoffs = origins[offset:offset + batch_windows]
        contexts = asof_contexts(values, ready_at, start, cutoffs, length)
        missing = np.isnan(contexts)
        masked_prices += int(missing.sum())
        eligible = ~missing.all(axis=1)
        covariates = {}
        for name, grid in covariate_grids.items():
            historical_values = asof_contexts(*grid, start, cutoffs, length)
            masked_covariates[name] += int(np.isnan(historical_values).sum())
            covariates[name] = historical_values
        if not eligible.any():
            continue
        inputs = []
        for index in np.flatnonzero(eligible):
            item = {"target": contexts[index]}
            if covariates:
                item["past_covariates"] = {name: history[index] for name, history in covariates.items()}
            inputs.append(item)
        with torch.inference_mode():
            quantiles, _ = pipeline.predict_quantiles(
                inputs, prediction_length=HORIZON, quantile_levels=[0.5],
                batch_size=batch_series, context_length=length, cross_learning=False,
            )
        if len(quantiles) != len(inputs) or any(q.shape != (1, HORIZON, 1) for q in quantiles):
            raise ValueError("Chronos-2 returned an incomplete forecast batch")
        matrix = torch.cat(quantiles, dim=0)[:, :, 0].cpu().numpy()
        if not np.isfinite(matrix).all():
            raise ValueError("Chronos-2 returned a nonfinite forecast batch")
        predictions.update(zip(cutoffs[eligible].tolist(), map(tuple, matrix.tolist()), strict=True))
        peak_bytes = max(peak_bytes, sample_memory())
        processed = offset + len(cutoffs)
        if offset == 0 or offset // log_step != processed // log_step:
            seconds = perf_counter() - started
            log(f"{processed:,}/{len(origins):,} windows · {seconds:.1f} s · {peak_bytes / GIB:.2f} GiB accelerator")
    return predictions, perf_counter() - started, peak_bytes / GIB, masked_prices, masked_covariates


def load_chronos_validation():
    """Load shared November price and demand contexts and exact price targets."""
    from aemo_demand import load_demand_history

    start_validation = int(datetime.fromisoformat(TRAINING_STOP).timestamp()) - INTERVAL
    stop_validation = int(datetime.fromisoformat(VALIDATION_STOP).timestamp())
    first = start_validation - (CONTEXT_SLOTS - 1) * INTERVAL
    history_start = datetime.fromtimestamp(first, AEST).isoformat(sep=" ")
    with closing(open_cleaned()) as cleaned:
        prices = load_price_history(cleaned, history_start, VALIDATION_STOP)
        demand = load_demand_history(cleaned, history_start, VALIDATION_STOP)
    candidates = range(start_validation, stop_validation - HORIZON * INTERVAL, INTERVAL)
    actuals = {
        origin: tuple(prices[target][0] for target in target_slots(origin))
        for origin in candidates if all(target in prices for target in target_slots(origin))
    }
    return first, prices, demand, actuals


def chronos_inference_device():
    """Return the available inference device and its cache and memory hooks."""
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.cuda.empty_cache, torch.cuda.memory_reserved
    if torch.backends.mps.is_available():
        return "mps", torch.mps.empty_cache, torch.mps.driver_allocated_memory
    no_op = lambda: 0
    return "cpu", no_op, no_op


def run_chronos_demand_validation(log=lambda message: None):
    """Return run details and per-cutoff medians from the three November forecasts."""
    import torch
    from chronos import BaseChronosPipeline, __version__

    first, prices, demand, actuals = load_chronos_validation()
    origins = np.fromiter(actuals, dtype=np.int64)
    price_values, price_ready = price_grid(prices, first, max(actuals))
    demand_grid = price_grid(demand, first, max(actuals))
    device, clear_cache, sample_memory = chronos_inference_device()

    report = {}
    forecasts = {}
    for checkpoint, revision, names in (
        (BOLT_CHECKPOINT, BOLT_REVISION, ("Chronos-Bolt",)),
        (CHECKPOINT, REVISION, ("Chronos-2 A", "Chronos-2 B")),
    ):
        pipeline = BaseChronosPipeline.from_pretrained(
            checkpoint, revision=revision, device_map=device, dtype=torch.float32,
        )
        pipeline.model.eval().requires_grad_(False)
        if (
            pipeline.model_context_length < CONTEXT_SLOTS
            or pipeline.model_prediction_length < HORIZON
            or 0.5 not in pipeline.quantiles
        ):
            raise ValueError(f"{checkpoint} does not support the requested context, horizon and median")
        for name in names:
            clear_cache()
            log(f"{name} · {device} · {len(origins):,} windows")
            has_demand = name == "Chronos-2 B"
            if checkpoint == BOLT_CHECKPOINT:
                predictions, elapsed, peak, masked_prices = predict_chronos(
                    pipeline, price_values, price_ready, first, origins, CONTEXT_SLOTS,
                    sample_memory=sample_memory, log=log,
                )
                batch_size, masked_demand = BOLT_BATCH_SIZE, None
            else:
                predictions, elapsed, peak, masked_prices, masked_demand = predict_chronos2(
                    pipeline, price_values, price_ready, first, origins, CONTEXT_SLOTS,
                    demand_grid=demand_grid if has_demand else None, sample_memory=sample_memory, log=log,
                )
                batch_size = BATCH_WINDOWS
            rss_scale = 1 if sys.platform == "darwin" else 1024
            rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale
            score = score_mae(predictions, actuals)
            report[name] = {
                "checkpoint": checkpoint, "revision": revision, "chronos_version": __version__,
                "torch_version": torch.__version__, "device": device, "dtype": "float32",
                "context_slots": CONTEXT_SLOTS, "context_limit": pipeline.model_context_length,
                "prediction_limit": pipeline.model_prediction_length, "batch_windows": batch_size,
                "price_masked_slots": masked_prices, "demand_masked_slots": masked_demand if has_demand else None,
                "past_covariates": ["demand_mw"] if has_demand else [], "future_covariates": [],
                "cross_learning": False, "inference_seconds": elapsed, "process_peak_rss_gib": rss_bytes / GIB,
                "peak_accelerator_gib": peak if device != "cpu" else None, **score,
            }
            forecasts[name] = predictions
            log(f"{name} complete · MAE {score['overall_mae']:.3f} · {elapsed:.2f} seconds")
        del pipeline
        clear_cache()
    return report, forecasts


if __name__ == "__main__":
    report, forecasts = run_chronos_demand_validation(log=lambda message: print(message, file=sys.stderr, flush=True))
    with NamedTemporaryFile(dir=REPORT_PATH.parent, delete=False, mode="w") as output:
        json.dump({"report": report, "forecasts": forecasts}, output, allow_nan=False)
    Path(output.name).replace(REPORT_PATH)
    print(REPORT_PATH)
