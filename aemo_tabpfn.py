"""Compare fixed TabPFN regression contexts on November validation."""

import json
import resource
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import perf_counter

import numpy as np

from aemo_baseline import load_validation_xy
from aemo_dataset import DATASET_DB, iter_prepared_xy, open_dataset, prepared_feature_names
from aemo_evaluation import compare_forecasts, score_mae
from aemo_features import AEST, HORIZON, INTERVAL, TRAINING_START, TRAINING_STOP


CONTEXT_SIZES = (1_000, 5_000, 10_000)
BATCH_SIZE = 512
REPORT_PATH = DATASET_DB.with_name("tabpfn_validation.json")
GIB = 1024 ** 3


def predict_tabpfn(regressor, inputs, *, batch_size=BATCH_SIZE):
    """Return median forecasts in the original query order."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    return np.concatenate([
        regressor.predict(inputs[start:start + batch_size], output_type="median")
        for start in range(0, len(inputs), batch_size)
    ])


def forecast_tabpfn_context(x, y, queries, make_regressor, synchronize, accelerator_memory, log):
    """Run the twelve fixed labelled contexts sequentially, reusing the checkpoint."""
    stop = Event()
    peak_bytes = 0

    def sample_memory():
        nonlocal peak_bytes
        while not stop.is_set():
            peak_bytes = max(peak_bytes, accelerator_memory())
            stop.wait(0.02)

    monitor = Thread(target=sample_memory, daemon=True)
    monitor.start()
    prep_seconds = inference_seconds = 0.0
    matrix = np.empty((len(queries), HORIZON))
    try:
        for horizon, targets in enumerate(y.T):
            started = perf_counter()
            regressor = make_regressor(x, targets)
            synchronize()
            prep_seconds += perf_counter() - started
            started = perf_counter()
            matrix[:, horizon] = predict_tabpfn(regressor, queries)
            synchronize()
            inference_seconds += perf_counter() - started
            del regressor
            log(f"Context {len(x):,} · horizon {(horizon + 1) * INTERVAL // 60} min")
    finally:
        stop.set()
        monitor.join()
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite predictions for context {len(x):,}")
    return matrix, prep_seconds, inference_seconds, peak_bytes / GIB


def _comparison_forecasts():
    # PyTorch and XGBoost use separate OpenMP runtimes on macOS. Start the
    # baseline replay in a fresh process to keep XGBoost's workers independent.
    script = """
import json
from aemo_xgboost import run_xgboost_validation
print(json.dumps(run_xgboost_validation()))
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=Path(__file__).resolve().parent,
        stdout=subprocess.PIPE, text=True, check=True,
    )
    report, predictions = json.loads(result.stdout)
    return report, {
        name: {int(origin): values for origin, values in forecast.items()}
        for name, forecast in predictions.items()
    }


def tabpfn_context_fitter(device):
    """Create a context fitter whose horizon regressors share frozen model weights."""
    import torch
    from tabpfn import ModelSpecs, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    weights = None
    metadata = {}

    def make_regressor(x, targets):
        nonlocal weights
        overrides = {"model_path": weights} if weights is not None else {}
        regressor = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, device=device, n_estimators=1, fit_mode="fit_with_cache",
            inference_config={"SUBSAMPLE_SAMPLES": None}, random_state=0, tuning_config=None, **overrides,
        )
        with torch.no_grad():
            regressor.fit(x, targets)
        if weights is None:
            weights = ModelSpecs(
                regressor.models_[0].requires_grad_(False), regressor.configs_[0], regressor.inference_config_,
                regressor.znorm_space_bardist_,
            )
            metadata.update(
                checkpoint=Path(regressor.model_path).name,
                context_limit=weights.inference_config.MAX_NUMBER_OF_SAMPLES,
                cpu_context_limit=weights.inference_config.MAX_CPU_SAMPLES,
            )
        if regressor.n_train_samples_ != len(x):
            raise ValueError("TabPFN used a different number of context rows")
        return regressor

    return make_regressor, metadata


def tabpfn_accelerator():
    """Return the supported accelerator and synchronization and memory functions."""
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.cuda.synchronize, torch.cuda.memory_reserved, torch.cuda.empty_cache
    if torch.backends.mps.is_available():
        return "mps", torch.mps.synchronize, torch.mps.driver_allocated_memory, torch.mps.empty_cache
    raise RuntimeError("TabPFN v2 requires an accelerator for the requested contexts within its device limits")


def evaluate_tabpfn_validation(log=lambda message: None):
    """Select a fixed labelled training context, then compare on common origins."""
    import torch
    device, synchronize, accelerator_memory, clear_cache = tabpfn_accelerator()
    with closing(open_dataset()) as dataset:
        feature_names = prepared_feature_names(dataset)
        training = list(iter_prepared_xy(
            dataset, feature_names, "train", TRAINING_START, TRAINING_STOP, latest=max(CONTEXT_SIZES),
        ))
        inputs, actuals = load_validation_xy(dataset)
    if len(training) < max(CONTEXT_SIZES):
        raise ValueError("Fewer than 10,000 eligible training rows are available")
    origins = tuple(inputs)
    width = len(feature_names)
    training_values = np.array([row[1:] for row in training], dtype=np.float32)
    queries = np.array([[row[name] for name in feature_names] for row in inputs.values()], dtype=np.float32)

    make_regressor, metadata = tabpfn_context_fitter(device)
    trials = []
    best_predictions = {}
    for count in CONTEXT_SIZES:
        clear_cache()
        context = training_values[-count:]
        matrix, prep, inference, gpu_gib = forecast_tabpfn_context(
            context[:, :width], context[:, width:], queries,
            make_regressor, synchronize, accelerator_memory, log,
        )
        predictions = dict(zip(origins, map(tuple, matrix.tolist()), strict=True))
        score = score_mae(predictions, actuals)
        trial = {
            "context_rows": count,
            "first_cutoff": datetime.fromtimestamp(training[-count][0], AEST).isoformat(sep=" "),
            "last_cutoff": datetime.fromtimestamp(training[-1][0], AEST).isoformat(sep=" "),
            **score,
            "context_seconds": prep,
            "inference_seconds": inference,
            "peak_accelerator_gib": gpu_gib,
        }
        if not trials or score["overall_mae"] < min(row["overall_mae"] for row in trials):
            best_predictions = predictions
        trials.append(trial)
        log(f"Context {count:,} complete · MAE {score['overall_mae']:.3f}")

    # RSS is the process high-water mark up to this point, before the baselines.
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    log("Replaying the other models on November in a separate process")
    baseline_report, forecasts = _comparison_forecasts()
    comparison = compare_forecasts({"TabPFN": best_predictions, **forecasts}, actuals)
    return {
        "tabpfn_version": version("tabpfn"),
        "torch_version": torch.__version__,
        "device": device,
        **metadata,
        "batch_size": BATCH_SIZE,
        "ensemble_members": 1,
        "peak_rss_gib": rss_bytes / GIB,
        "trials": trials,
        "selected": min(trials, key=lambda row: row["overall_mae"]),
        "comparison": comparison,
        "coverage": {"TabPFN": len(best_predictions), **baseline_report["coverage"]},
        "validation_windows": baseline_report["validation_windows"],
        "unavailable_inputs": baseline_report["unavailable_inputs"],
        "unmatched_aemo": baseline_report["unmatched_aemo"],
    }


if __name__ == "__main__":
    report = evaluate_tabpfn_validation(log=lambda message: print(message, file=sys.stderr, flush=True))
    with NamedTemporaryFile(dir=REPORT_PATH.parent, delete=False, mode="w") as output:
        json.dump(report, output, indent=2)
    Path(output.name).replace(REPORT_PATH)
    print(REPORT_PATH)
