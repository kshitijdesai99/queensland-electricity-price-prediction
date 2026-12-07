"""Run November Chronos-2 with historical price, demand and supply."""

import json
import resource
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from aemo_chronos import GIB
from aemo_chronos_demand import (
    CHECKPOINT,
    CONTEXT_SLOTS,
    REVISION,
    chronos_inference_device,
    load_chronos_validation,
    predict_chronos2_covariates,
)
from aemo_dataset import DATASET_DB, VALIDATION_STOP
from aemo_evaluation import score_mae
from aemo_features import AEST, HORIZON, price_grid


NAME = "Chronos-2 C"
BATCH_WINDOWS = 16
REPORT_PATH = DATASET_DB.with_name("feature_c_chronos.json")


def run_chronos_supply_validation(log=lambda message: None):
    """Return November metrics and 12 medians per complete target window."""
    import torch
    from chronos import BaseChronosPipeline, __version__

    from aemo_supply import load_supply_history

    first, prices, demand, actuals = load_chronos_validation()
    history_start = datetime.fromtimestamp(first, AEST).isoformat(sep=" ")
    supply = load_supply_history(history_start, VALIDATION_STOP)
    if len(supply) != 5 or not all(supply.values()):
        raise ValueError("Chronos-2 C requires observations for all five supply series")

    origins = np.fromiter(actuals, dtype=np.int64)
    last_origin = max(actuals)
    price_values, price_ready = price_grid(prices, first, last_origin)
    covariate_grids = {
        name: price_grid(history, first, last_origin)
        for name, history in {"demand_mw": demand, **supply}.items()
    }
    if any(np.isnan(values).all() for values, _ in covariate_grids.values()):
        raise ValueError("Each Chronos-2 C covariate needs eligible history")

    device, clear_cache, sample_memory = chronos_inference_device()
    pipeline = BaseChronosPipeline.from_pretrained(
        CHECKPOINT, revision=REVISION, device_map=device, dtype=torch.float32,
    )
    pipeline.model.eval().requires_grad_(False)
    if (
        pipeline.model_context_length < CONTEXT_SLOTS
        or pipeline.model_prediction_length < HORIZON
        or 0.5 not in pipeline.quantiles
    ):
        raise ValueError(f"{CHECKPOINT} does not support the requested context, horizon and median")

    clear_cache()
    log(f"{NAME} · {device} · {len(origins):,} windows · {BATCH_WINDOWS} windows per batch")
    forecasts, elapsed, peak, masked_prices, masked_covariates = predict_chronos2_covariates(
        pipeline, price_values, price_ready, first, origins, CONTEXT_SLOTS,
        covariate_grids=covariate_grids, batch_windows=BATCH_WINDOWS, sample_memory=sample_memory, log=log,
    )
    rss_scale = 1 if sys.platform == "darwin" else 1024
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale
    score = score_mae(forecasts, actuals)
    report = {
        "checkpoint": CHECKPOINT, "revision": REVISION, "chronos_version": __version__,
        "torch_version": torch.__version__, "device": device, "dtype": "float32",
        "context_slots": CONTEXT_SLOTS, "context_limit": pipeline.model_context_length,
        "prediction_limit": pipeline.model_prediction_length, "prediction_length": HORIZON,
        "batch_windows": BATCH_WINDOWS, "price_masked_slots": masked_prices,
        "demand_masked_slots": masked_covariates["demand_mw"],
        "supply_masked_slots": {name: masked_covariates[name] for name in supply},
        "past_covariates": list(covariate_grids), "future_covariates": [],
        "cross_learning": False, "inference_seconds": elapsed, "process_peak_rss_gib": rss_bytes / GIB,
        "peak_accelerator_gib": peak if device != "cpu" else None, **score,
    }
    del pipeline
    clear_cache()
    log(f"{NAME} complete · MAE {score['overall_mae']:.3f} · {elapsed:.2f} seconds")
    return {NAME: report}, {NAME: forecasts}


if __name__ == "__main__":
    report, forecasts = run_chronos_supply_validation(log=lambda message: print(message, file=sys.stderr, flush=True))
    with NamedTemporaryFile(dir=REPORT_PATH.parent, delete=False, mode="w") as output:
        json.dump({"report": report, "forecasts": forecasts}, output, allow_nan=False)
    Path(output.name).replace(REPORT_PATH)
    print(REPORT_PATH)
