"""Evaluate the price persistence baseline on the November validation split."""

import json
from contextlib import closing
from datetime import datetime, timedelta

from aemo_cleaning import open_cleaned
from aemo_dataset import VALIDATION_STOP, iter_prepared_xy, open_dataset, prepared_feature_names
from aemo_evaluation import align_forecasts, score_mae
from aemo_features import AEST, HORIZON, INTERVAL, TRAINING_STOP, target_slots


def predict_persistence(inputs):
    """Repeat each window's latest eligible electricity price for 12 intervals."""
    return {origin: (features["price_current"],) * HORIZON for origin, features in inputs.items()}


def _validation_cutoffs():
    step = timedelta(seconds=INTERVAL)
    return tuple(
        (datetime.fromisoformat(boundary) - step).isoformat(sep=" ")
        for boundary in (TRAINING_STOP, VALIDATION_STOP)
    )


def _aest(stamp):
    return datetime.fromtimestamp(stamp, AEST).isoformat(sep=" ")


def load_validation_xy(connection):
    """Read only validation features and labels, using the prepared input schema."""
    columns = prepared_feature_names(connection)
    rows = iter_prepared_xy(connection, columns, "validation", TRAINING_STOP, VALIDATION_STOP)
    inputs, actuals = {}, {}
    for origin, *values in rows:
        inputs[origin] = dict(zip(columns, values[:len(columns)], strict=True))
        actuals[origin] = tuple(values[len(columns):])
    return inputs, actuals


def load_validation_aemo(connection):
    """Stream AEMO forecast targets within the November validation split."""
    return connection.execute("""
        SELECT unixepoch(run_at), unixepoch(target_at), unixepoch(issue_at), forecast_aud_mwh
        FROM forecasts
        WHERE run_at >= ? AND run_at < ? AND target_at >= ? AND target_at < ?
    """, (TRAINING_STOP, VALIDATION_STOP, TRAINING_STOP, VALIDATION_STOP))


def evaluate_persistence_validation():
    """Score all validation windows and then both forecasts on the matched subset."""
    with closing(open_dataset()) as dataset:
        inputs, actuals = load_validation_xy(dataset)
        missing_inputs = [
            {"prediction_at": origin, "target_start": target, "reason": missing}
            for origin, target, missing in dataset.execute("""
                SELECT prediction_at, target_start, missing_features FROM unavailable_inputs
                WHERE split = 'validation' AND prediction_at >= ? AND prediction_at < ?
                  AND complete_target_window = 1
                ORDER BY prediction_at
            """, _validation_cutoffs())
        ]
    predictions = predict_persistence(inputs)
    with closing(open_cleaned()) as cleaned:
        paired = align_forecasts(predictions, load_validation_aemo(cleaned), actuals)
    issue_offsets = [issued - origin for origin, issued in paired["issue_times"].items()]
    return {
        "candidate_windows": len(actuals) + len(missing_inputs),
        "persistence_validation": score_mae(predictions, actuals),
        "persistence_matched": score_mae(paired["model"], paired["actuals"]),
        "aemo_matched": score_mae(paired["benchmark"], paired["actuals"]),
        "aemo_issue_offset_seconds": [min(issue_offsets), max(issue_offsets)],
        "unavailable_inputs": missing_inputs,
        "unmatched_aemo": [
            {
                "prediction_at": _aest(origin),
                "target_start": _aest(target_slots(origin)[0]),
                "reason": reason,
            }
            for origin, reason in paired["unmatched"].items()
        ],
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_persistence_validation(), indent=2))
