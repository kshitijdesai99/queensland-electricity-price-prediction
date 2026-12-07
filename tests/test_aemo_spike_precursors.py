"""Automated verification tests for Task 13 price spike precursor analysis."""

import unittest
from datetime import datetime

import numpy as np

from aemo_features import INTERVAL
from aemo_spike_precursors import (
    LEAD_MINUTES,
    PRECURSOR_NAMES,
    benjamini_hochberg,
    compute_horizon_correlations,
    filter_fresh_onsets,
    group_spike_events,
    matched_pre_spike_comparison,
    nonlinear_threshold_analysis,
)


def _epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


class Task13SpikePrecursorsTest(unittest.TestCase):
    def test_group_spike_events_and_filter_fresh_onsets(self):
        t0 = _epoch("2026-05-01 17:00:00+10:00")
        prices = {
            t0: (260.0, t0),
            t0 + INTERVAL: (310.0, t0 + INTERVAL),
            # 10-min gap -> second event within 60-min cooldown
            t0 + 3 * INTERVAL: (255.0, t0 + 3 * INTERVAL),
            # 90-min gap after end -> fresh isolated onset
            t0 + 22 * INTERVAL: (280.0, t0 + 22 * INTERVAL),
        }
        events = group_spike_events(prices, threshold=250.0)
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0]["onset_slot"], t0)
        self.assertEqual(events[0]["duration_minutes"], 10)
        self.assertAlmostEqual(events[0]["peak_price"], 310.0)

        fresh = filter_fresh_onsets(events, cooldown_seconds=3600)
        self.assertEqual(len(fresh), 2)
        self.assertEqual([e["onset_slot"] for e in fresh], [t0, t0 + 22 * INTERVAL])

    def test_benjamini_hochberg_fdr_exact_values(self):
        qs = benjamini_hochberg([0.001, 0.04, 0.03, 0.5])
        # Sorted: 0.001 (r1->0.004), 0.03 (r2->0.06), 0.04 (r3->0.0533 -> monotone min=0.0533), 0.5 (r4->0.5)
        self.assertAlmostEqual(qs[0], 0.004)
        self.assertAlmostEqual(qs[1], 0.04 * 4 / 3)
        self.assertAlmostEqual(qs[2], 0.04 * 4 / 3)
        self.assertAlmostEqual(qs[3], 0.5)

    def test_matched_comparison_and_correlations_detect_synthetic_precursor(self):
        rng = np.random.default_rng(123)
        # 20 days of 5-minute data at hour 17 (12 slots per day -> 240 origins)
        base = _epoch("2026-05-01 17:00:00+10:00")
        origins = []
        for day in range(20):
            for step in range(12):
                origins.append(base + day * 86400 + step * INTERVAL)
        origins = np.array(origins, dtype=np.int64)
        n = len(origins)

        # Days 0..9 have a spike at 17:30; days 10..19 have no spikes
        spike_slots = {base + day * 86400 + 6 * INTERVAL for day in range(10)}
        fresh_events = [{"onset_slot": s, "end_slot": s} for s in sorted(spike_slots)]

        precursors = {name: rng.normal(0.0, 1.0, size=n) for name in PRECURSOR_NAMES}
        # Make price_current strictly < 250 everywhere (non-spiking origins) and strongly elevated 30m before spikes
        precursors["price_current"] = rng.normal(80.0, 5.0, size=n)
        for day in range(10):
            # At 17:00 (30m before 17:30 spike), elevate demand_current and price_current
            idx = day * 12
            precursors["demand_current"][idx] = 10.0 + rng.normal(0.0, 0.2)
            precursors["price_current"][idx] = 180.0 + rng.normal(0.0, 2.0)

        targets = {lead: np.full(n, 80.0) for lead in LEAD_MINUTES}
        for day in range(10):
            targets[30][day * 12] = 320.0

        matched_rows, clean_n = matched_pre_spike_comparison(
            origins, precursors, spike_slots, fresh_events, match_month=True,
        )
        self.assertGreater(clean_n, 0)
        dem30 = next(r for r in matched_rows if r["precursor"] == "demand_current" and r["lead_min"] == 30)
        self.assertEqual(dem30["n_events"], 10)
        self.assertEqual(dem30["n_day_clusters"], 10)
        self.assertGreater(dem30["cohens_d"], 5.0)
        self.assertLess(dem30["fdr_q_value"], 0.001)

        corr_rows = compute_horizon_correlations(origins, precursors, targets, threshold=250.0)
        c30 = next(r for r in corr_rows if r["precursor"] == "price_current" and r["lead_min"] == 30)
        self.assertGreater(c30["pearson_occ"], 0.8)
        self.assertGreater(c30["spearman_occ"], 0.2)

        nl = nonlinear_threshold_analysis(precursors, targets, ["price_current"], lead=30, threshold=250.0)
        top_bin = nl["price_current"]["bins"][-1]
        self.assertGreater(top_bin["lift"], 5.0)


if __name__ == "__main__":
    unittest.main()
