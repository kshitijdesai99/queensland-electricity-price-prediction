"""Feature Set A for Queensland prices at historical five-minute cutoffs."""

from datetime import datetime, timedelta, timezone
from math import fsum, sqrt


TRAINING_START = "2021-10-01 00:00:00+10:00"
TRAINING_STOP = "2026-11-01 00:00:00+10:00"
AEST = timezone(timedelta(hours=10), "AEST")
INTERVAL = 300
BUFFER = 300
LATE_UPDATE_LIMIT = 300
HORIZON = 12
HOUR = 12 * INTERVAL
DAY = 24 * HOUR
LAGS = {
    "price_lag_5m": INTERVAL,
    "price_lag_15m": 3 * INTERVAL,
    "price_lag_30m": 6 * INTERVAL,
    "price_lag_60m": HOUR,
    "price_lag_24h": DAY,
}
FEATURES = ("price_current", *LAGS, "price_mean_60m", "price_std_60m", "hour_of_day", "day_of_week")
FEATURE_COLUMNS = {
    name: "INTEGER" if name in ("hour_of_day", "day_of_week") else "REAL"
    for name in FEATURES
}


def load_price_history(connection, start=TRAINING_START, stop=TRAINING_STOP):
    """Load settlement times, prices and update times from one specified period."""
    return {
        slot: (price, changed)
        for slot, price, changed in connection.execute("""
            SELECT unixepoch(interval_at), price_aud_mwh, unixepoch(last_changed_at)
            FROM spot_prices
            WHERE interval_at >= ? AND interval_at < ?
        """, (start, stop))
    }


def _is_late(slot, changed):
    return changed is not None and changed - slot > LATE_UPDATE_LIMIT


def historical_price_availability(prices):
    """Map eligible input prices to their first usable historical cutoff."""
    # LASTCHANGED plus five minutes estimates availability of the archived value.
    # The settlement bound keeps a future target out of the input history.
    return {
        slot: max(slot, changed + BUFFER)
        for slot, (_, changed) in prices.items()
        if changed is not None and not _is_late(slot, changed)
    }


def price_grid(prices, start, end):
    """Keep each settlement slot with its input value and first eligible cutoff."""
    import numpy as np

    eligible = historical_price_availability(prices)
    slots = range(start, end + 1, INTERVAL)
    values = np.array([prices[slot][0] if slot in eligible else np.nan for slot in slots])
    ready_at = np.array([eligible.get(slot, np.inf) for slot in slots])
    return values, ready_at


def target_slots(origin):
    """Return the next 12 settlement timestamps on the five-minute grid."""
    return range(origin + INTERVAL, origin + (HORIZON + 1) * INTERVAL, INTERVAL)


def iter_price_features(prices, *, last_origin=None):
    """Yield (cutoff, latest price timestamp, Feature Set A values) rows."""
    if not prices:
        return
    available_at = historical_price_availability(prices)

    def price_as_of(slot, origin):
        ready = available_at.get(slot)
        if ready is not None and ready <= origin:
            return prices[slot][0]
        return None

    events = iter(sorted((ready, slot) for slot, ready in available_at.items()))
    event = next(events, None)
    latest = None
    if last_origin is None:
        last_origin = max(prices)
    for origin in range(min(prices) + DAY, last_origin + 1, INTERVAL):
        while event is not None and event[0] <= origin:
            latest = event[1] if latest is None else max(latest, event[1])
            event = next(events, None)

        current = prices[latest][0] if latest is not None else None
        rolling = (
            [price_as_of(slot, origin) for slot in range(latest - HOUR + INTERVAL, latest + 1, INTERVAL)]
            if latest is not None else []
        )
        average = deviation = None
        if len(rolling) == 12 and None not in rolling:
            average = fsum(rolling) / len(rolling)
            deviation = sqrt(fsum((price - average) ** 2 for price in rolling) / len(rolling))

        time_aest = datetime.fromtimestamp(origin, AEST)
        features = {
            "prediction_at": time_aest.isoformat(sep=" "),
            "price_current": current,
            **{name: price_as_of(origin - lag, origin) for name, lag in LAGS.items()},
            "price_mean_60m": average,
            "price_std_60m": deviation,
            "hour_of_day": time_aest.hour,
            "day_of_week": time_aest.weekday(),
        }
        yield origin, latest, features


def iter_feature_candidates(prices, *, last_origin=None):
    """Yield as-of features and their exact next 12 target timestamps."""
    if not prices:
        return
    if last_origin is None:
        last_origin = max(prices) - HORIZON * INTERVAL
    for origin, latest, features in iter_price_features(prices, last_origin=last_origin):
        yield origin, latest, features, target_slots(origin)


def iter_feature_set_a(prices):
    """Yield the ten features for each usable origin, without generating labels."""
    for _, _, features, targets in iter_feature_candidates(prices):
        if None not in features.values() and all(slot in prices for slot in targets):
            yield features


def summarise_feature_set_a(prices, sample_size=6):
    summary = {
        "source_slots": len(prices),
        "late_input_records": sum(_is_late(slot, changed) for slot, (_, changed) in prices.items()),
        "candidate_windows": 0,
        "skipped_inputs": 0,
        "skipped_targets": 0,
        "usable_windows": 0,
        "usable_with_late_targets": 0,
        "usable_with_current_interval": 0,
        "missing_by_feature": dict.fromkeys(FEATURES, 0),
        "sample": [],
    }
    for origin, latest, features, targets in iter_feature_candidates(prices):
        summary["candidate_windows"] += 1
        missing = [name for name in FEATURES if features[name] is None]
        for name in missing:
            summary["missing_by_feature"][name] += 1
        if missing:
            summary["skipped_inputs"] += 1
        elif any(slot not in prices for slot in targets):
            summary["skipped_targets"] += 1
        else:
            summary["usable_windows"] += 1
            summary["usable_with_current_interval"] += latest == origin
            summary["usable_with_late_targets"] += any(
                _is_late(slot, prices[slot][1]) for slot in targets
            )
            if len(summary["sample"]) < sample_size:
                summary["sample"].append(features)
    return summary
