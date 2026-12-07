import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def data_acquisition():
    import marimo as mo

    mo.md("""
    # Queensland electricity price forecasting (QLD1)

    Predict the next hour of wholesale electricity spot prices in Queensland at five-minute resolution (12 horizons) and evaluate whether machine learning and time-series foundation models outperform AEMO's five-minute predispatch (P5MIN) benchmark.

    ### Causal reading guide (Start → End)

    | Section | Stage | Causal progression & key question |
    |---|---|---|
    | **01–03** | Data & EDA | Acquire raw AEMO archives, clean & verify physical dispatch runs, inspect price/demand dynamics. |
    | **04–05** | Feature Set A & Splits | Enforce strict `LASTCHANGED + 300 s` availability rules and build chronological train/val/test X–Y matrices. |
    | **06–10** | Model Selection (Nov 2026) | Benchmark Persistence, ARIMA, XGBoost, TabPFN, and Chronos on November validation. |
    | **B & C** | Incremental Features | Add historical demand (**Set B**) and supply/generation/interchange (**Set C**); select Chronos-2 C & XGBoost C. |
    | **11** | Independent Test (1–6 Dec) | Evaluate locked Chronos-2 C & XGBoost C on held-out December without retraining; audit AEMO issue-time offset. |
    | **12** | Error Analysis | Diagnose *where* and *why* errors occur: price regimes, diurnal patterns, 3 Dec spike, and the 5-minute gap. |
    | **13** | Spike Precursor Analysis | Discover statistically significant physical early-warning signals 5–60 min before ≥ $250/MWh spikes (pre-Dec only). |
    | **14** | Spike-Aware Validation | Test precursor features (Exp 1), per-target spike weights (Exp 2), and combined model (Exp 3) on Aug–Nov 2025. |
    | **15** | Final Cumulative Comparison | Evaluate locked Spike-Aware XGBoost on November & retrospective December against all baselines. |
    | **16** | Conclusion | Synthesise independent test findings, retrospective spike experiments, limitations, and future work. |

    ---

    ## 01 · Data acquisition

    Raw five-minute data for **QLD1**. The notebook streams Queensland rows from the
    original AEMO ZIPs. All timestamps are in NEM market time (AEST, UTC+10).

    | Experiment phase | Dates |
    | --- | --- |
    | Training | All available five-minute spot-price history through 31 October 2026 |
    | Validation | 1–30 November 2026 |
    | Final training | Combine training and validation after model selection |
    | Test | 1–6 December 2026, through the latest available actuals |

    Produce 12 five-minute predictions per forecast and score with MAE.

    [AEMO monthly archives](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/)
    · [Dispatch reports](https://nemweb.com.au/Reports/Archive/DispatchIS_Reports/)
    · [Five-minute forecast reports](https://nemweb.com.au/Reports/Archive/P5_Reports/)
    """)
    return (mo,)


@app.cell(hide_code=True)
def load_raw_data():
    from aemo_acquisition import load_raw

    raw_spot_prices, raw_demand, raw_aemo_forecasts = load_raw()
    raw_datasets = {
        "Spot price (AUD/MWh)": raw_spot_prices,
        "Dispatch demand (MW)": raw_demand,
        "AEMO forecast price (AUD/MWh)": raw_aemo_forecasts,
    }
    return raw_aemo_forecasts, raw_datasets, raw_demand, raw_spot_prices


@app.cell(hide_code=True)
def coverage_and_columns(mo, raw_datasets):
    mo.vstack([
        mo.md("### Available data"),
        mo.ui.table(
            [
                {
                    "Dataset": _label,
                    "AEMO table": _data.name,
                    "Queensland rows": _data.shape[0],
                    "Columns": _data.shape[1],
                    "First actual or target": _data.summary["target_min"],
                    "Last actual or target": _data.summary["target_max"],
                }
                for _label, _data in raw_datasets.items()
            ],
            selection=None,
        ),
        mo.accordion({
            _label: mo.md(", ".join(f"`{_column}`" for _column in _data.columns))
            for _label, _data in raw_datasets.items()
        }),
        mo.md(
            "Column counts cover every source schema plus `REPORT_CREATED_AT`. "
            "Available five-minute spot settlement starts on 1 October 2021. "
            "[AEMO five-minute settlement](https://www.aemo.com.au/initiatives/trials-and-initiatives/"
            "past-trials-and-initiatives/nem-five-minute-settlement)"
        ),
    ])


@app.cell(hide_code=True)
def sample_records(mo, raw_datasets):
    _sample_columns = {
        "Spot price (AUD/MWh)": ("SETTLEMENTDATE", "REGIONID", "INTERVENTION", "RRP", "REPORT_CREATED_AT"),
        "Dispatch demand (MW)": ("SETTLEMENTDATE", "REGIONID", "INTERVENTION", "TOTALDEMAND", "REPORT_CREATED_AT"),
        "AEMO forecast price (AUD/MWh)": (
            "REPORT_CREATED_AT", "RUN_DATETIME", "INTERVAL_DATETIME", "REGIONID", "RRP", "LASTCHANGED"
        ),
    }
    mo.vstack([
        mo.md("### Sample records"),
        *[
            mo.vstack([
                mo.md(f"**{_label}**"),
                mo.ui.table(
                    [
                        {_key: _row.get(_key) for _key in _sample_columns[_label]}
                        for _row in _data.summary["monthly_examples"][:3] + _data.summary["recent_examples"][:3]
                    ],
                    selection=None,
                ),
            ])
            for _label, _data in raw_datasets.items()
        ],
    ])


@app.cell(hide_code=True)
def forecast_timing(mo, raw_aemo_forecasts, raw_datasets, raw_spot_prices):
    _forecast = raw_aemo_forecasts.summary
    _latest_actual = raw_spot_prices.summary["latest_shared_actual"]
    _missing = {
        _label: len(_data.summary["missing_intervals"])
        for _label, _data in raw_datasets.items()
    }
    mo.vstack([
        mo.md(f"""
        ### Forecast timestamps and availability

        **Latest available price and demand interval:** {_latest_actual} AEST. Some
        forecast targets are later than the latest available actual price.

        **Forecast run range:** {_forecast['run_min']} to {_forecast['run_max']} AEST.
        `RUN_DATETIME` identifies the first target of the run. `INTERVAL_DATETIME`
        identifies the target interval of each row.

        **Report creation timestamps:** {_forecast['first_report_created']} to
        {_forecast['last_report_created']} AEST. These come from individual report
        headers and are available on {_forecast['issue_rows']:,} Queensland rows.
        The monthly extracts have `LASTCHANGED`, a source record timestamp.
        Separate report creation times are unavailable in the monthly extracts.

        **12-target check:** {_forecast['complete_reported_runs']:,} of
        {_forecast['reported_runs']:,} individual forecast reports have all
        12 expected target timestamps.

        **Gaps across the downloaded date ranges:** {_missing['Spot price (AUD/MWh)']:,} price
        intervals, {_missing['Dispatch demand (MW)']:,} demand intervals, and
        {_missing['AEMO forecast price (AUD/MWh)']:,} forecast runs.
        """),
        mo.accordion({
            "Missing forecast run timestamps": mo.md(
                "\n".join(f"- {_stamp}" for _stamp in _forecast["missing_intervals"])
                or "Every five-minute run timestamp is present."
            ),
        }),
        mo.md("**Targets from the latest forecast report**"),
        mo.ui.table(
            [
                {_key: _row.get(_key) for _key in (
                    "REPORT_CREATED_AT", "RUN_DATETIME", "INTERVAL_DATETIME", "RRP"
                )}
                for _row in _forecast["recent_examples"]
            ],
            selection=None,
        ),
    ])


@app.cell(hide_code=True)
def data_cleaning(mo):
    mo.md("""
    ## 02 · Data cleaning

    The cleaned tables use QLD1 records and Queensland time (AEST, UTC+10).
    The import validates that prices and demand are finite numbers, that dispatch IDs
    and intervention flags are integers, and that run and target times fall on
    five-minute boundaries. It preserves negative prices and price spikes.

    For spot prices and AEMO forecasts, the cleaned tables use the pricing run.
    For demand, they use the physical run when AEMO provides one. The duplicate check includes
    the intervention flag so each published run is checked separately.

    [AEMO intervention records](https://visualisations.aemo.com.au/aemo/di-help/Content/Data_Model/Electricity_Data_Model_Package_Summary_54.pdf#page=10)
    """)


@app.cell(hide_code=True)
def load_cleaned_data():
    from contextlib import closing
    from json import loads
    from sqlite3 import Row

    from aemo_cleaning import CLEAN_DB, build_clean, open_cleaned

    clean_database = CLEAN_DB
    if not clean_database.is_file():
        build_clean()


    def query_cleaned(sql, parameters=()):
        """Query the Queensland SQLite snapshot."""
        with closing(open_cleaned(clean_database)) as connection:
            connection.row_factory = Row
            return [dict(row) for row in connection.execute(sql, parameters)]


    cleaning_report = loads(query_cleaned("SELECT report FROM cleaning_report")[0]["report"])
    return cleaning_report, query_cleaned


@app.cell(hide_code=True)
def cleaning_counts(
    cleaning_report,
    mo,
    query_cleaned,
    raw_aemo_forecasts,
    raw_demand,
    raw_spot_prices,
):
    _tables = (
        ("Spot price", raw_spot_prices, "spot_prices"),
        ("Dispatch demand", raw_demand, "demand"),
        ("AEMO forecast price", raw_aemo_forecasts, "forecasts"),
    )
    mo.vstack([
        mo.md("### Sizes before and after cleaning"),
        mo.ui.table(
            [
                {
                    "Dataset": _label,
                    "Raw rows": _counts["before"],
                    "Raw columns": _raw.shape[1],
                    "Clean rows": _counts["after"],
                    "Clean columns": len(query_cleaned(f"PRAGMA table_info({_view})")),
                    "Identical duplicates": _counts["identical_duplicates"],
                    "Conflicting duplicates": _counts["conflicting_duplicates"],
                    "Alternate runs": _counts["alternate_runs_omitted"],
                }
                for _label, _raw, _view in _tables
                for _counts in [cleaning_report["datasets"][_raw.name]]
            ],
            selection=None,
        ),
        mo.md(
            "Duplicate checks compare source records for the same identifiers and intervention flag. The cleaned tables "
            "keep the price or demand, matching timestamps, and timing metadata."
        ),
    ])


@app.cell(hide_code=True)
def intervention_audit(mo, query_cleaned):
    _paired = (
        ("Spot price", "source_prices", "p.interval_at = a.interval_at"),
        ("Dispatch demand", "source_demand", "p.interval_at = a.interval_at"),
        ("AEMO forecast price", "source_forecasts", "p.run_at = a.run_at AND p.target_at = a.target_at"),
    )
    mo.vstack([
        mo.md("### AEMO intervention records"),
        mo.ui.table(
            [
                {"Dataset": _label, **query_cleaned(f"""
                    SELECT count(*) AS "Paired rows",
                           coalesce(sum(p.value <> a.value), 0) AS "Pairs with different values"
                    FROM {_table} a JOIN {_table} p ON {_key}
                    WHERE a.intervention = 1 AND p.intervention = 0
                """)[0]}
                for _label, _table, _key in _paired
            ],
            selection=None,
        ),
        mo.ui.table(
            query_cleaned("""
                SELECT p.interval_at AS "Queensland interval",
                       p.value AS "Pricing run ($/MWh)", a.value AS "Physical run ($/MWh)"
                FROM source_prices p JOIN source_prices a ON p.interval_at = a.interval_at
                WHERE p.intervention = 0 AND a.intervention = 1 AND p.value <> a.value
                ORDER BY p.interval_at LIMIT 3
            """),
            selection=None,
        ),
    ])


@app.cell(hide_code=True)
def cleaned_timestamp_joins(cleaning_report, mo, query_cleaned):
    _joined = cleaning_report["joins"]
    _first_targets = query_cleaned("""
        SELECT count(*) AS paired, sum(p.report_created_at <= f.issue_at) AS actual_created
        FROM evaluation_pairs f JOIN spot_prices p ON p.interval_at = f.target_at
        WHERE f.run_at = f.target_at
    """)[0]
    mo.vstack([
        mo.md("### Timestamp joins"),
        mo.ui.table(
            [
                {"Check": _label, "Rows": _joined[_key]}
                for _label, _key in (
                    ("Price and demand matched", "actuals_matched"),
                    ("Prices without demand", "prices_without_demand"),
                    ("Demand without a price", "demand_without_prices"),
                    ("Forecast targets matched to actual prices", "forecasts_matched"),
                    ("Forecast targets without an actual price", "forecasts_without_actual"),
                    ("Forecast rows without a recorded issue time", "forecasts_missing_issue"),
                    ("Forecast rows with a recorded issue time and an actual price", "forecasts_matched_with_issue"),
                )
            ],
            selection=None,
        ),
        mo.md(
            "The `evaluation_pairs` view uses Queensland, recorded issue time and "
            "target interval as the forecast key. Older monthly rows retain the run "
            "and target timestamps in `forecasts`. Their issue-time field is blank.\n\n"
            f"For {_first_targets['actual_created'] or 0:,} of {_first_targets['paired']:,} paired "
            "first targets, AEMO created the target's dispatch report by the forecast's "
            "creation time. This timing matters when choosing inputs for evaluation."
        ),
        mo.ui.table(
            query_cleaned("""
                SELECT issue_at, target_at, forecast_aud_mwh, actual_aud_mwh
                FROM evaluation_pairs
                WHERE run_at >= '2026-12-06 16:50:00+10:00'
                ORDER BY run_at, target_at LIMIT 3
            """),
            selection=None,
        ),
    ])


@app.cell(hide_code=True)
def eda_training_data(mo):
    from contextlib import closing as _closing
    from sqlite3 import Row as _Row

    from aemo_cleaning import open_cleaned as _open_cleaned

    _eda_bounds = ("2021-10-01 00:00:00+10:00", "2026-11-01 00:00:00+10:00")
    with _closing(_open_cleaned()) as _connection:
        _connection.row_factory = _Row
        eda_daily = [
            dict(_row) for _row in _connection.execute("""
                SELECT substr(interval_at, 1, 10) AS day,
                       min(price_aud_mwh) AS price_low, max(price_aud_mwh) AS price_high,
                       min(demand_mw) AS demand_low, max(demand_mw) AS demand_high
                FROM actuals
                WHERE interval_at >= ? AND interval_at < ?
                GROUP BY day ORDER BY day
            """, _eda_bounds)
        ]
        eda_hourly = [
            dict(_row) for _row in _connection.execute("""
                SELECT substr(interval_at, 12, 2) AS hour,
                       avg(price_aud_mwh) AS average_price, count(*) AS observations
                FROM spot_prices
                WHERE interval_at >= ? AND interval_at < ?
                GROUP BY hour ORDER BY hour
            """, _eda_bounds)
        ]

    mo.md("""
    ## 03 · Minimal EDA

    Queensland training data from 1 October 2021 through 31 October 2026 (AEST).
    Each daily range shows the lowest and highest five-minute observations.
    """)
    return eda_daily, eda_hourly


@app.cell(hide_code=True)
def eda_chart_helpers(mo):
    from json import dumps as _dumps


    def eda_show(spec):
        """Render a Vega-Lite specification in Marimo."""
        class Chart:
            def _mime_(self):
                return "application/vnd.vegalite.v6+json", _dumps(spec)

        return mo.as_html(Chart())


    def eda_range_panel(metric, label, unit, color, *, height, show_dates=True):
        """Draw the range of observations for each day on a shared time axis."""
        return {
            "width": "container",
            "height": height,
            "mark": {"type": "rule", "color": color, "opacity": 0.72},
            "encoding": {
                "x": {
                    "field": "day", "type": "temporal", "scale": {"type": "utc"},
                    "axis": {"title": None, "format": "%b %Y", "tickCount": 6} if show_dates else None,
                },
                "y": {
                    "field": f"{metric}_low", "type": "quantitative",
                    "title": f"{label} ({unit})",
                    "scale": {"zero": metric == "price"},
                    "axis": {"format": ",.0f", "tickCount": 5},
                },
                "y2": {"field": f"{metric}_high"},
                "tooltip": [
                    {"field": "day", "type": "temporal", "title": "Date", "format": "%d %b %Y"},
                    {"field": f"{metric}_low", "type": "quantitative", "title": f"Low ({unit})", "format": ",.2f"},
                    {"field": f"{metric}_high", "type": "quantitative", "title": f"High ({unit})", "format": ",.2f"},
                ],
            },
        }

    return eda_range_panel, eda_show


@app.cell(hide_code=True)
def eda_historical_prices(eda_daily, eda_range_panel, eda_show, mo):
    _lowest = min(_row["price_low"] for _row in eda_daily)
    _highest = max(_row["price_high"] for _row in eda_daily)
    mo.vstack([
        mo.md("### Historical electricity prices"),
        eda_show({
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "description": "Daily five-minute spot price ranges for Queensland's training period.",
            "data": {"values": eda_daily},
            "autosize": {"type": "fit-x", "contains": "padding"},
            **eda_range_panel("price", "Spot price", "AUD/MWh", "#386dca", height=230),
        }),
        mo.md(
            f"Prices often fell below zero. Short spikes reached **{_highest:,.2f} AUD/MWh**, "
            f"and the lowest price was **{_lowest:,.0f} AUD/MWh**."
        ),
    ])


@app.cell(hide_code=True)
def eda_hourly_prices(eda_hourly, eda_show, mo):
    _low_hour = min(eda_hourly, key=lambda _row: _row["average_price"])
    _high_hour = max(eda_hourly, key=lambda _row: _row["average_price"])
    mo.vstack([
        mo.md("### Average price by hour of day"),
        eda_show({
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "description": "Average of the original five-minute prices grouped by hour in Queensland time.",
            "data": {"values": eda_hourly},
            "width": "container",
            "height": 200,
            "autosize": {"type": "fit-x", "contains": "padding"},
            "mark": {"type": "bar", "color": "#386dca"},
            "encoding": {
                "x": {"field": "hour", "type": "ordinal", "title": "Hour beginning (AEST)", "axis": {"labelAngle": 0}},
                "y": {"field": "average_price", "type": "quantitative", "title": "Average price (AUD/MWh)"},
                "tooltip": [
                    {"field": "hour", "type": "ordinal", "title": "Hour beginning (AEST)"},
                    {"field": "average_price", "type": "quantitative", "title": "Average price (AUD/MWh)", "format": ",.2f"},
                ],
            },
        }),
        mo.md(
            f"The average was lowest in the **{_low_hour['hour']}:00** hour "
            f"({_low_hour['average_price']:,.0f} AUD/MWh) and highest in the "
            f"**{_high_hour['hour']}:00** hour ({_high_hour['average_price']:,.0f} AUD/MWh)."
        ),
    ])


@app.cell(hide_code=True)
def eda_aligned_price_demand(eda_daily, eda_range_panel, eda_show, mo):
    from datetime import date as _date

    _price_peak = max(eda_daily, key=lambda _row: _row["price_high"])
    _demand_peak = max(eda_daily, key=lambda _row: _row["demand_high"])
    mo.vstack([
        mo.md("### Electricity price and demand over time"),
        eda_show({
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "description": "Daily price and demand ranges stacked on the same calendar axis.",
            "data": {"values": eda_daily},
            "spacing": 10,
            "resolve": {"scale": {"x": "shared", "y": "independent"}},
            "vconcat": [
                eda_range_panel("price", "Spot price", "AUD/MWh", "#386dca", height=145, show_dates=False),
                eda_range_panel("demand", "Demand", "MW", "#158170", height=145),
            ],
        }),
        mo.md(
            "Demand shows seasonal peaks. The largest price spike and the largest demand "
            f"peak fell on different days, **{_date.fromisoformat(_price_peak['day']):%d %b %Y}** "
            f"and **{_date.fromisoformat(_demand_peak['day']):%d %b %Y}**, respectively."
        ),
    ])


@app.cell(hide_code=True)
def feature_a_training(mo):
    from contextlib import closing as _closing

    from aemo_cleaning import open_cleaned as _open_cleaned
    from aemo_features import iter_feature_set_a
    from aemo_features import load_price_history as _load_price_history
    from aemo_features import summarise_feature_set_a as _summarise_feature_set_a

    with _closing(_open_cleaned()) as _connection:
        feature_a_price_history = _load_price_history(_connection)

    feature_a_summary = _summarise_feature_set_a(feature_a_price_history)

    mo.md("""
    ## 04 · Feature Set A

    Historical Queensland prices use **LASTCHANGED + 5 minutes** as an estimate of
    availability. The monthly archive gives the last update time for the stored
    price. Its public posting time is unknown. Prices updated more than five
    minutes after their interval ended are excluded from inputs and retained as
    labels.

    At each five-minute prediction cutoff, inputs have settlement timestamps at
    or before the cutoff. Lags are measured from the cutoff on the original grid.
    The rolling mean and population standard deviation use 12 consecutive prices
    ending at the latest eligible price. Missing slots make a window unusable
    when the slot is required. Hours and weekdays use AEST, with Monday as 0.

    Candidate windows cover the existing training period, with 24 hours of history
    and 12 future target intervals. The late-update rule applies to inputs.
    """)
    return (feature_a_summary,)


@app.cell(hide_code=True)
def feature_a_results(feature_a_summary, mo):
    _counts = feature_a_summary
    mo.vstack([
        mo.md(
            f"**{_counts['usable_windows']:,} usable windows** of "
            f"{_counts['candidate_windows']:,} candidates. "
            f"{_counts['skipped_inputs']:,} have unavailable inputs and "
            f"{_counts['skipped_targets']:,} have missing labels after the input check. "
            f"**{_counts['usable_with_late_targets']:,}** usable windows include at least "
            "one late-updated label."
        ),
        mo.md("### Unavailable input values across candidate windows"),
        mo.ui.table(
            [
                {"Feature": _feature, "Unavailable": _missing}
                for _feature, _missing in _counts["missing_by_feature"].items()
            ],
            selection=None,
        ),
        mo.md(
            "A candidate can be missing several features. "
            f"The price for the interval ending at the cutoff was eligible in "
            f"{_counts['usable_with_current_interval']:,} usable windows. The other "
            "usable windows use the previous interval for `price_current`."
        ),
        mo.md("### Sample usable training windows"),
        mo.ui.table(_counts["sample"], selection=None),
    ])


@app.cell(hide_code=True)
def dataset_preparation(mo):
    from contextlib import closing as _closing
    from json import loads as _loads
    from sqlite3 import Row as _Row

    from aemo_dataset import DATASET_DB as _DATASET_DB
    from aemo_dataset import build_dataset as _build_dataset
    from aemo_dataset import open_dataset as _open_dataset

    if not _DATASET_DB.is_file():
        _build_dataset()


    def query_prepared_dataset(sql, parameters=()):
        with _closing(_open_dataset()) as _db:
            _db.row_factory = _Row
            return [dict(_row) for _row in _db.execute(sql, parameters)]


    prepared_dataset_summary = _loads(query_prepared_dataset("SELECT report FROM dataset_report")[0]["report"])

    mo.md("""
    ## 05 · Dataset preparation

    **X** contains the 10 Feature Set A inputs and **Y** contains the next 12 actual
    prices. Both views are chronological and share the prediction timestamp. The
    shape counts exclude timestamps and split labels.

    Each row belongs to the split containing all 12 targets. Earlier intervals can
    supply input history when the existing availability rule permits it. Late-updated
    prices remain eligible as labels. Testing ends at the last actual in the
    held-out snapshot.
    """)
    return prepared_dataset_summary, query_prepared_dataset


@app.cell(hide_code=True)
def prepared_dataset_results(
    mo,
    prepared_dataset_summary,
    query_prepared_dataset,
):
    _unavailable = query_prepared_dataset("""
        SELECT split AS "Split", prediction_at AS "Prediction time (AEST)",
               target_start AS "First target (AEST)", missing_features AS "Unavailable inputs"
        FROM unavailable_inputs ORDER BY prediction_at
    """)

    mo.vstack([
        mo.md("### Dataset shapes and missing values"),
        mo.ui.table(
            [
                {
                    "Split": _split.capitalize(),
                    "X shape": f"{_entry['x_shape'][0]:,} × {_entry['x_shape'][1]}",
                    "Y shape": f"{_entry['y_shape'][0]:,} × {_entry['y_shape'][1]}",
                    "Missing X values": _entry["x_missing_values"],
                    "Missing Y values": _entry["y_missing_values"],
                    "Skipped for unavailable inputs": _entry["input_skips"],
                    "Targets cross a boundary or extend beyond actuals": _entry["target_boundary_skips"],
                }
                for _split, _entry in prepared_dataset_summary.items()
            ],
            selection=None,
        ),
        mo.md("### Validation and testing prediction times with unavailable inputs"),
        mo.ui.table(_unavailable, selection=None) if _unavailable else mo.md("All required inputs are available."),
        mo.md(
            f"Testing input skips: **{prepared_dataset_summary['test']['unavailable_input_timestamps']:,}**."
        ),
        mo.md("### Sample matched training rows"),
        mo.md("**X · inputs at the prediction time**"),
        mo.ui.table(query_prepared_dataset("SELECT * FROM X WHERE split = 'train' LIMIT 2"), selection=None),
        mo.md("**Y · actual prices in AUD/MWh at +5 through +60 minutes**"),
        mo.ui.table(query_prepared_dataset("SELECT * FROM Y WHERE split = 'train' LIMIT 2"), selection=None),
    ])


@app.cell(hide_code=True)
def persistence_validation(mo):
    from aemo_baseline import evaluate_persistence_validation as _evaluate_persistence_validation

    persistence_report = _evaluate_persistence_validation()

    mo.md("""
    ## 06 · Persistence baseline

    For each validation prediction time, persistence repeats Feature Set A's
    `price_current` at all 12 horizons. AEMO labels each run by its first target, so
    the comparison matches that run to the model's nominal five-minute origin and
    checks every target timestamp. Paired runs require a recorded AEMO issue time.
    """)
    return (persistence_report,)


@app.cell(hide_code=True)
def persistence_results(eda_show, mo, persistence_report):
    from aemo_features import INTERVAL as _INTERVAL

    _result = persistence_report
    _all = _result["persistence_validation"]
    _model = _result["persistence_matched"]
    _aemo = _result["aemo_matched"]
    _horizons = [
        {
            "Horizon (min)": _step * (_INTERVAL // 60),
            "Persistence, all": _full,
            "Persistence, paired": _paired,
            "AEMO, paired": _benchmark,
        }
        for _step, (_full, _paired, _benchmark) in enumerate(
            zip(_all["mae_by_horizon"], _model["mae_by_horizon"], _aemo["mae_by_horizon"], strict=True), 1
        )
    ]
    _plot_values = [
        {"minutes": _row["Horizon (min)"], "method": _name, "mae": _row[_column]}
        for _row in _horizons
        for _name, _column in (("Persistence", "Persistence, paired"), ("AEMO", "AEMO, paired"))
    ]
    _exceptions = [
        {"Stage": _stage, "Prediction cutoff (AEST)": _row["prediction_at"],
         "First target (AEST)": _row["target_start"], "Reason": _row["reason"]}
        for _stage, _rows in (("Input unavailable", _result["unavailable_inputs"]), ("AEMO match", _result["unmatched_aemo"]))
        for _row in _rows
    ]
    _issue_min, _issue_max = _result["aemo_issue_offset_seconds"]

    mo.vstack([
        mo.md("### Validation MAE"),
        mo.ui.table(
            [
                {"Forecast": _name, "Windows": _score["windows"],
                 "Overall MAE (AUD/MWh)": round(_score["overall_mae"], 3)}
                for _name, _score in (("Persistence, all", _all),
                                       ("Persistence, paired", _model), ("AEMO, paired", _aemo))
            ],
            selection=None,
        ),
        eda_show({
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "description": "Persistence and AEMO mean absolute error on the same November validation windows.",
            "data": {"values": _plot_values},
            "width": "container",
            "height": 245,
            "autosize": {"type": "fit-x", "contains": "padding"},
            "mark": {"type": "line", "point": True, "strokeWidth": 2},
            "encoding": {
                "x": {
                    "field": "minutes", "type": "quantitative", "title": "Forecast horizon (minutes)",
                    "scale": {"domain": [5, 60], "nice": False},
                    "axis": {"values": [_row["Horizon (min)"] for _row in _horizons]},
                },
                "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)",
                      "scale": {"zero": True}},
                "color": {
                    "field": "method", "type": "nominal", "title": None,
                    "scale": {"domain": ["Persistence", "AEMO"], "range": ["#386dca", "#158170"]},
                    "legend": {"orient": "top"},
                },
                "tooltip": [
                    {"field": "method", "type": "nominal", "title": "Forecast"},
                    {"field": "minutes", "type": "quantitative", "title": "Horizon (min)"},
                    {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "format": ".3f"},
                ],
            },
        }),
        mo.ui.table(
            [
                {_key: (_value if _key == "Horizon (min)" else round(_value, 3))
                 for _key, _value in _row.items()}
                for _row in _horizons
            ],
            selection=None,
        ),
        mo.md(
            f"**Coverage.** Persistence scored {_all['windows']:,} of "
            f"{_result['candidate_windows']:,} validation windows with all 12 targets inside "
            f"November. The comparison uses {_model['windows']:,} paired windows. "
            f"Recorded AEMO issue times were {_issue_min}–{_issue_max} seconds after "
            "the cutoffs used to build the persistence inputs."
        ),
        mo.md("### Unmatched validation timestamps"),
        mo.ui.table(_exceptions, selection=None) if _exceptions else mo.md("All validation windows matched."),
    ])


@app.cell(hide_code=True)
def arima_validation(mo):
    from aemo_arima import evaluate_arima_validation as _evaluate_arima_validation

    arima_report = _evaluate_arima_validation()

    mo.md("""
    ## 07 · ARIMA baseline

    Price-only ARIMA fits end at the training cutoff. During validation, their
    parameters stay fixed and the state uses only prices eligible at each
    five-minute cutoff. Unavailable prices remain missing on the original grid.
    The fit with the lowest November validation MAE is used in the comparison.
    """)
    return (arima_report,)


@app.cell(hide_code=True)
def arima_results(arima_report, eda_show, mo):
    from aemo_features import INTERVAL as _INTERVAL

    _selected = arima_report["selected"]
    _comparison = arima_report["comparison"]
    _all = arima_report["arima_validation"]
    _scores = [
        {
            "Horizon (min)": _step * (_INTERVAL // 60),
            "ARIMA, all": _all["mae_by_horizon"][_step - 1],
            **{_model: _result["mae_by_horizon"][_step - 1] for _model, _result in _comparison.items()},
        }
        for _step in range(1, len(_all["mae_by_horizon"]) + 1)
    ]
    _plot = [
        {"minutes": _item["Horizon (min)"], "method": _model, "mae": _item[_model]}
        for _item in _scores for _model in _comparison
    ]

    mo.vstack([
        mo.md("### History and ARIMA order selection"),
        mo.ui.table(
            [
                {
                    "History (days)": _trial["history_days"],
                    "Order": str(tuple(_trial["order"])),
                    "Missing training slots": _trial["training_missing"],
                    "Fit (seconds)": round(_trial["fit_seconds"], 3),
                    "Forecast batch (seconds)": round(_trial["inference_seconds"], 3)
                        if "inference_seconds" in _trial else None,
                    "Validation MAE (AUD/MWh)": round(_trial["validation_mae"], 3)
                        if "validation_mae" in _trial else None,
                    "Converged": _trial["converged"],
                    "Notes": " ".join(_trial["warnings"] + ([_trial["error"]] if "error" in _trial else [])),
                }
                for _trial in arima_report["trials"]
            ],
            selection=None,
        ),
        mo.md(
            f"Selected **ARIMA{tuple(_selected['order'])} with {_selected['history_days']} days**. "
            f"Training window {_selected['training_start'][:10]} to {arima_report['training_cutoff'][:19]} AEST. "
            f"Validation MAE was **{_all['overall_mae']:.3f} AUD/MWh** across "
            f"{_all['windows']:,} windows. The full forecast batch took "
            f"{_selected['inference_seconds']:.3f} seconds on this machine."
        ),
        mo.md("### MAE on common validation windows"),
        mo.ui.table(
            [
                {"Forecast": _name, "Common windows": _result["windows"],
                 "Overall MAE (AUD/MWh)": round(_result["overall_mae"], 3)}
                for _name, _result in _comparison.items()
            ],
            selection=None,
        ),
        eda_show({
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "description": "ARIMA, persistence and AEMO MAE at each horizon on common validation windows.",
            "data": {"values": _plot},
            "width": "container",
            "height": 245,
            "autosize": {"type": "fit-x", "contains": "padding"},
            "mark": {"type": "line", "point": True, "strokeWidth": 2},
            "encoding": {
                "x": {
                    "field": "minutes", "type": "quantitative", "title": "Forecast horizon (minutes)",
                    "scale": {"domain": [5, 60], "nice": False},
                    "axis": {"values": [_row["Horizon (min)"] for _row in _scores]},
                },
                "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)",
                      "scale": {"zero": True}},
                "color": {"field": "method", "type": "nominal", "title": None,
                          "scale": {"domain": ["ARIMA", "Persistence", "AEMO"],
                                    "range": ["#b85920", "#386dca", "#158170"]},
                          "legend": {"orient": "top"}},
                "tooltip": [
                    {"field": "method", "type": "nominal", "title": "Forecast"},
                    {"field": "minutes", "type": "quantitative", "title": "Horizon (min)"},
                    {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "format": ".3f"},
                ],
            },
        }),
        mo.ui.table([
            {_key: (_value if _key == "Horizon (min)" else round(_value, 3))
             for _key, _value in _row.items()}
            for _row in _scores
        ], selection=None),
        mo.md(
            f"**Coverage.** ARIMA forecast {_selected['forecast_windows']:,} of "
            f"{arima_report['validation_origins']:,} validation cutoffs with 12 targets inside November. "
            f"Persistence has {arima_report['persistence_windows']:,} windows. "
            "The three-way comparison uses the matching origin and target intervals."
        ),
        mo.ui.table(
            [
                {"Prediction cutoff (AEST)": _cutoff, "Reason": "Persistence input unavailable"}
                for _cutoff in arima_report["persistence_unavailable"]
            ] + [
                {"Prediction cutoff (AEST)": _row["prediction_at"], "Reason": _row["reason"]}
                for _row in arima_report["unmatched_aemo"]
            ],
            selection=None,
        ),
    ])


@app.cell(hide_code=True)
def _(mo):
    from aemo_xgboost import evaluate_xgboost_validation as _evaluate_xgboost_validation

    xgboost_report = _evaluate_xgboost_validation()

    mo.md('''
    ## 08 · XGBoost

    Twelve independent regressors use Feature Set A and the absolute-error objective.
    History selection and tuning both use the same November validation windows.
    ''')
    return (xgboost_report,)


@app.cell(hide_code=True)
def _(eda_show, mo, xgboost_report):
    from aemo_xgboost import BASE_PARAMS as _base_parameters

    _selected = xgboost_report["selected"]
    _win = xgboost_report["history_winner"]
    _comparison = xgboost_report["comparison"]
    _coverage = xgboost_report["coverage"]
    _timing = xgboost_report["timing"]
    _horizons = [5 * (_i + 1) for _i in range(len(_comparison["XGBoost"]["mae_by_horizon"]))]
    _colors = ["#7a4692", "#b85920", "#386dca", "#158170"]
    _plot = [
        {"horizon": _horizon, "model": _name, "mae": _mae}
        for _name, _score in _comparison.items()
        for _horizon, _mae in zip(_horizons, _score["mae_by_horizon"], strict=True)
    ]
    xgboost_mae_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE for XGBoost, ARIMA, persistence and AEMO on common November windows.",
        "data": {"values": _plot},
        "width": "container",
        "height": 260,
        "autosize": {"type": "fit-x", "contains": "padding"},
        "mark": {"type": "line", "point": True, "strokeWidth": 2},
        "encoding": {
            "x": {"field": "horizon", "type": "quantitative", "title": "Forecast horizon (minutes)",
                  "axis": {"values": _horizons}, "scale": {"domain": [_horizons[0], _horizons[-1]]}},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}},
            "color": {"field": "model", "type": "nominal", "title": None,
                      "scale": {"domain": list(_comparison), "range": _colors}, "legend": {"orient": "top"}},
            "tooltip": [
                {"field": "model", "type": "nominal", "title": "Forecast"},
                {"field": "horizon", "type": "quantitative", "title": "Horizon (min)"},
                {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "format": ".3f"},
            ],
        },
    }
    _all = xgboost_report["xgboost_validation"]
    _total = xgboost_report["validation_windows"]
    _common = _comparison["XGBoost"]["windows"]
    _settings = ", ".join(f"{_key}={_selected[_key]}" for _key in _base_parameters)
    _exceptions = [
        {"Prediction cutoff (AEST)": _cutoff, "Reason": "Feature Set A input unavailable"}
        for _cutoff in xgboost_report["unavailable_inputs"]
    ] + [
        {"Prediction cutoff (AEST)": _row["prediction_at"], "Reason": _row["reason"]}
        for _row in xgboost_report["unmatched_aemo"]
    ]

    mo.vstack([
        mo.md("### History and hyperparameter selection"),
        mo.ui.table([
            {
                "Stage": _trial["stage"],
                "History": f"{_trial['history_days']} days" if _trial["history_days"] else "All available",
                "History start (AEST)": _trial["history_start"],
                "Training windows": _trial["training_windows"],
                **{_key: _trial[_key] for _key in _base_parameters},
                "Fit (s)": round(_trial["fit_seconds"], 3),
                "Forecast batch (s)": round(_trial["inference_seconds"], 3),
                "November MAE (AUD/MWh)": round(_trial["validation_mae"], 3),
            }
            for _trial in xgboost_report["trials"]
        ], selection=None, page_size=len(xgboost_report["trials"])),
        mo.md(
            f"The selected history contains **{_win['training_windows']:,}** windows. "
            f"The selected settings are `{_settings}`. The selected model scored "
            f"**{_all['overall_mae']:.3f} AUD/MWh** across all {_all['windows']:,} available Feature Set A windows. "
            f"Fits used XGBoost {xgboost_report['version']} and {xgboost_report['threads']} CPU threads."
        ),
        mo.md("### MAE on common November windows"),
        mo.ui.table([
            {
                "Forecast": _name,
                "Overall MAE (AUD/MWh)": round(_score["overall_mae"], 3),
                "Coverage": f"{_coverage[_name]:,} / {_total:,}",
                "Fit (s)": round(_timing[_name][0], 3) if _timing[_name][0] is not None else None,
                "Forecast batch (s)": round(_timing[_name][1], 4) if _timing[_name][1] is not None else None,
            }
            for _name, _score in _comparison.items()
        ], selection=None),
        mo.md(
            f"MAE uses the same **{_common:,}** forecast windows for all four methods. "
            "Fit and inference times measure local execution for each method's full batch. "
            "Coverage counts November windows with all 12 targets and an eligible forecast."
        ),
        eda_show(xgboost_mae_spec),
        mo.ui.table([
            {
                "Horizon (min)": _horizon,
                **{_name: round(_score["mae_by_horizon"][_idx], 3) for _name, _score in _comparison.items()},
            }
            for _idx, _horizon in enumerate(_horizons)
        ], selection=None, page_size=len(_horizons)),
        mo.md("### Feature importance by forecast horizon"),
        mo.md("Each value is a feature’s percentage of total split gain for that horizon."),
        mo.ui.table([
            {
                "Horizon (min)": _row["horizon_minutes"],
                **{
                    _name: round(100 * _gain, 2)
                    for _name, _gain in _row.items()
                    if _name != "horizon_minutes"
                },
            }
            for _row in xgboost_report["feature_importance"]
        ], selection=None, page_size=len(_horizons)),
        mo.md("### Unmatched validation windows"),
        mo.ui.table(_exceptions, selection=None, page_size=len(_exceptions)) if _exceptions
            else mo.md("All validation windows matched."),
    ])
    return (xgboost_mae_spec,)


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_tabpfn import REPORT_PATH as _report_path

    tabpfn_report = _json.loads(_report_path.read_text()) if _report_path.exists() else None

    mo.vstack([
        mo.md("## 09 · TabPFN"),
        mo.md(
            "Each horizon uses a fixed labelled training context and the same frozen pretrained weights. "
            "Validation queries are batched and scored using the predictive median."
            if tabpfn_report is not None else
            "Run `uv run python aemo_tabpfn.py` on a machine with a supported accelerator, then rerun this cell to load the results."
        ),
    ])
    return (tabpfn_report,)


@app.cell(hide_code=True)
def _(eda_show, mo, tabpfn_report, xgboost_mae_spec):
    mo.stop(tabpfn_report is None)
    _selected = tabpfn_report["selected"]
    _comparison = tabpfn_report["comparison"]
    _coverage = tabpfn_report["coverage"]
    _total = tabpfn_report["validation_windows"]
    _horizons = [5 * (_i + 1) for _i in range(len(_selected["mae_by_horizon"]))]
    _plot = [
        {"horizon": _horizon, "model": _name, "mae": _mae}
        for _name, _score in _comparison.items()
        for _horizon, _mae in zip(_horizons, _score["mae_by_horizon"], strict=True)
    ]
    _encoding = xgboost_mae_spec["encoding"]
    tabpfn_mae_spec = {
        **xgboost_mae_spec,
        "description": "MAE for TabPFN, XGBoost, ARIMA, persistence and AEMO on common November windows.",
        "data": {"values": _plot},
        "encoding": {
            **_encoding,
            "color": {
                **_encoding["color"],
                "scale": {"domain": list(_comparison),
                          "range": ["#946d11", "#7a4692", "#b85920", "#386dca", "#158170"]},
            },
        },
    }
    _missing_inputs = tabpfn_report["unavailable_inputs"]
    _unmatched = tabpfn_report["unmatched_aemo"]
    _device = tabpfn_report["device"].upper()
    mo.vstack([
        mo.md("### Context selection"),
        mo.md(
            f"TabPFN {tabpfn_report['tabpfn_version']} and PyTorch {tabpfn_report['torch_version']} "
            f"ran on {_device}, with {tabpfn_report['ensemble_members']} ensemble member and "
            f"batches of up to {tabpfn_report['batch_size']:,} queries. "
            f"The v2 checkpoint supports {tabpfn_report['context_limit']:,} context rows on an accelerator "
            f"and applies a default CPU limit of {tabpfn_report['cpu_context_limit']:,} rows. "
            "[Prior Labs TabPFN v2 checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-reg)"
        ),
        mo.ui.table([
            {
                "Context rows": _row["context_rows"],
                "First cutoff (AEST)": _row["first_cutoff"][:16],
                "Last cutoff (AEST)": _row["last_cutoff"][:16],
                "Context prep (s)": round(_row["context_seconds"], 2),
                "Inference (s)": round(_row["inference_seconds"], 2),
                "Accelerator peak (GiB)": round(_row["peak_accelerator_gib"], 2),
                "November MAE (AUD/MWh)": round(_row["overall_mae"], 3),
            }
            for _row in tabpfn_report["trials"]
        ], selection=None),
        mo.md(
            f"The **{_selected['context_rows']:,}-row context** had the lowest overall November MAE "
            f"across {_selected['windows']:,} available windows. "
            f"Peak process RSS was {tabpfn_report['peak_rss_gib']:.2f} GiB before running the other models. "
            "Accelerator peaks sample driver allocations, including reserved memory. "
            "On Apple Silicon the memory is shared, so these figures can overlap."
        ),
        mo.md("### MAE on common November windows"),
        mo.ui.table([
            {
                "Forecast": _name,
                "Overall MAE (AUD/MWh)": round(_score["overall_mae"], 3),
                "Common windows": _score["windows"],
                "Coverage": f"{_coverage[_name]:,} / {_total:,}",
            }
            for _name, _score in _comparison.items()
        ], selection=None),
        eda_show(tabpfn_mae_spec),
        mo.ui.table([
            {
                "Horizon (min)": _horizon,
                **{_name: round(_score["mae_by_horizon"][_idx], 3) for _name, _score in _comparison.items()},
            }
            for _idx, _horizon in enumerate(_horizons)
        ], selection=None, page_size=len(_horizons)),
        mo.md(
            f"{len(_missing_inputs)} windows lacked a required Feature Set A input. "
            f"{len(_unmatched)} AEMO window was unmatched because its forecast issue time was missing."
        ),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_chronos import REPORT_PATH as _report_path

    chronos_report = _json.loads(_report_path.read_text()) if _report_path.exists() else None

    mo.vstack([
        mo.md("## 10 · Chronos"),
        mo.md(
            "Chronos-Bolt predicts the median for the 12 intervals after each cutoff. "
            "Inputs are raw prices on the five-minute grid. Unavailable slots stay masked."
            if chronos_report is not None else
            "Run `uv run python aemo_chronos.py` first, then rerun this cell to load the results."
        ),
    ])
    return (chronos_report,)


@app.cell(hide_code=True)
def _(chronos_report, eda_show, mo, xgboost_mae_spec):
    mo.stop(chronos_report is None)
    _selected = chronos_report["selected"]
    _comparison = chronos_report["comparison"]
    _coverage = chronos_report["coverage"]
    _total = chronos_report["validation_windows"]
    _horizons = [5 * (_i + 1) for _i in range(len(_selected["mae_by_horizon"]))]
    _plot = [
        {"horizon": _horizon, "model": _name, "mae": _mae}
        for _name, _score in _comparison.items()
        for _horizon, _mae in zip(_horizons, _score["mae_by_horizon"], strict=True)
    ]
    _encoding = xgboost_mae_spec["encoding"]
    chronos_mae_spec = {
        **xgboost_mae_spec,
        "description": "MAE by forecast horizon for all six methods on common November windows.",
        "data": {"values": _plot},
        "encoding": {
            **_encoding,
            "color": {
                **_encoding["color"],
                "scale": {"domain": list(_comparison),
                          "range": ["#30343b", "#946d11", "#7a4692", "#b85920", "#386dca", "#158170"]},
            },
        },
    }

    mo.vstack([
        mo.md("### Context selection"),
        mo.md(
            f"Chronos {chronos_report['chronos_version']} and PyTorch {chronos_report['torch_version']} "
            f"ran on {chronos_report['device'].upper()} in float32, "
            f"in batches of up to {chronos_report['batch_size']:,} independent windows. "
            f"The checkpoint supports {chronos_report['context_limit']:,} context slots and "
            f"{chronos_report['prediction_limit']} forecast steps. "
            "[Chronos-Bolt Small configuration](https://huggingface.co/amazon/chronos-bolt-small/blob/772f3d25d38aec6d914c8949dab4462e2d46f5d8/config.json)"
        ),
        mo.ui.table([
            {
                "Context": f"{_row['hours']} hours" if _row["hours"] < 168 else "7 days",
                "Slots": _row["context_slots"],
                "Masked slots (%)": round(100 * _row["masked_fraction"], 3),
                "Inference (s)": round(_row["inference_seconds"], 2),
                **({"Accelerator peak (GiB)": round(_row["peak_accelerator_gib"], 2)}
                   if _row["peak_accelerator_gib"] is not None else {}),
                "Windows": _row["windows"],
                "November MAE (AUD/MWh)": round(_row["overall_mae"], 3),
            }
            for _row in chronos_report["trials"]
        ], selection=None),
        mo.md(
            f"The **{_selected['context_slots']:,}-slot context** had the lowest November MAE. "
            f"Peak resident memory for the run was **{chronos_report['peak_rss_gib']:.2f} GiB**. "
            "Inference times include building and masking each batch and exclude checkpoint loading."
        ),
        mo.md("### MAE on common November windows"),
        mo.ui.table([
            {
                "Forecast": _name,
                "Overall MAE (AUD/MWh)": round(_score["overall_mae"], 3),
                "Common windows": _score["windows"],
                "Coverage": f"{_coverage[_name]:,} / {_total:,}",
            }
            for _name, _score in _comparison.items()
        ], selection=None),
        eda_show(chronos_mae_spec),
        mo.ui.table([
            {
                "Horizon (min)": _horizon,
                **{_name: round(_score["mae_by_horizon"][_idx], 3) for _name, _score in _comparison.items()},
            }
            for _idx, _horizon in enumerate(_horizons)
        ], selection=None, page_size=len(_horizons)),
        mo.md(
            f"{len(chronos_report['unavailable_inputs'])} windows lacked a required Feature Set A input. "
            f"{len(chronos_report['unmatched_aemo'])} additional window lacked a recorded AEMO issue time."
        ),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_feature_b import REPORT_PATH as _report_path

    feature_b_report = _json.loads(_report_path.read_text())["report"] if _report_path.exists() else None

    mo.vstack([
        mo.md("## Feature Set B · Electricity demand"),
        mo.md(
            "Six as-of demand features extend the original price and calendar inputs. "
            "The model comparison uses identical November forecast windows."
            if feature_b_report is not None else
            "Run `uv run python aemo_feature_b.py` on an accelerator to generate the results."
        ),
    ])
    return (feature_b_report,)


@app.cell(hide_code=True)
def _(feature_b_report, mo):
    mo.stop(feature_b_report is None)
    _data = feature_b_report["dataset"]
    _price_rows = feature_b_report["price_only_rows"]
    _timing = _data["demand_timing"]
    _live = _timing["prior_live_capture"]
    _live_range = _live["seconds_after_lastchanged"]
    _live_summary = (
        f"The {_live['rows']} reports from the earlier live capture were retrieved "
        f"{_live_range['min']:.0f}–{_live_range['max']:.0f} seconds after demand LASTCHANGED."
        if _live_range else "The local live capture was unavailable for this run."
    )

    mo.vstack([
        mo.md("### Availability and prepared datasets"),
        mo.md(
            f"The archive contained {_timing['source_slots']:,} demand rows through November. "
            f"{_timing['late_updates_excluded']:,} updates more than five minutes after settlement "
            "were excluded from inputs. Other rows become eligible at the later of settlement and "
            "LASTCHANGED plus five minutes. The mean requires 12 consecutive eligible slots. "
            + _live_summary
        ),
        mo.ui.table([
            {
                "Split": _split.title(),
                "Feature Set A rows": _price_rows[_split],
                "Feature Set B X": " × ".join(f"{_v:,}" for _v in _data[_split]["x_shape"]),
                "Feature Set B Y": " × ".join(f"{_v:,}" for _v in _data[_split]["y_shape"]),
                "Missing X": _data[_split]["x_missing_values"],
                "Missing Y": _data[_split]["y_missing_values"],
                "Input exclusions": _data[_split]["input_skips"],
                "Additional demand exclusions": _data[_split]["demand_only_input_skips"],
                "Target boundary exclusions": _data[_split]["target_boundary_skips"],
            }
            for _split in ("train", "validation")
        ], selection=None),
        mo.ui.table([
            {
                "Demand feature": _name,
                "Missing training windows": _count,
                "Missing November windows": _data["validation"]["missing_by_demand_feature"][_name],
            }
            for _name, _count in _data["train"]["missing_by_demand_feature"].items()
        ], selection=None),
        mo.md("### Excluded November cutoffs"),
        mo.ui.table(feature_b_report["excluded_validation"], selection=None),
    ])


@app.cell(hide_code=True)
def _(eda_show, feature_b_report, mo):
    mo.stop(feature_b_report is None)
    _rows = feature_b_report["comparison"]
    _scores = feature_b_report["scores"]
    _details = feature_b_report["runtime"]
    _coverage = feature_b_report["coverage"]
    _total = feature_b_report["validation_windows"]
    _horizons = [5 * (_i + 1) for _i in range(len(_scores["AEMO"]["mae_by_horizon"]))]
    _pairs = [(_row["model"], _row["model_a"], _row["model_b"])
              for _row in _rows if _row["model_a"] != _row["model_b"]]
    _groups = ["Feature Set A", "Feature Set B", "AEMO"]
    _colors = ["#677383", "#335fc4", "#168170"]

    feature_b_overall_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Overall MAE for Features A and B on identical November forecasts.",
        "width": "container",
        "height": 225,
        "data": {"values": [
            {"model": _row["model"], "set": _set, "mae": _row[_key]}
            for _row in _rows for _set, _key in zip(_groups[:2], ("mae_a", "mae_b"), strict=True)
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "model", "type": "nominal", "sort": [_row["model"] for _row in _rows],
                  "axis": {"labelAngle": 0}, "title": None},
            "xOffset": {"field": "set", "sort": _groups},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}},
            "color": {"field": "set", "type": "nominal", "title": None,
                      "scale": {"domain": _groups[:2], "range": _colors[:2]}, "legend": {"orient": "top"}},
            "tooltip": [
                {"field": "model", "type": "nominal", "title": "Forecast"},
                {"field": "set", "type": "nominal", "title": "Feature set"},
                {"field": "mae", "type": "quantitative", "format": ".3f", "title": "MAE (AUD/MWh)"},
            ],
        },
    }

    feature_b_horizon_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Paired forecast MAE by horizon, with AEMO on each panel.",
        "data": {"values": [
            {"model": _title, "set": _set, "minutes": _h, "mae": _mae}
            for _title, _a, _b in _pairs
            for _set, _name in zip(_groups, (_a, _b, "AEMO"), strict=True)
            for _h, _mae in zip(_horizons, _scores[_name]["mae_by_horizon"], strict=True)
        ]},
        "facet": {"field": "model", "type": "nominal", "title": None, "sort": [_pair[0] for _pair in _pairs]},
        "columns": 2,
        "spec": {
            "width": 285, "height": 155,
            "mark": {"type": "line", "point": True, "strokeWidth": 2},
            "encoding": {
                "x": {"field": "minutes", "type": "quantitative", "title": "Forecast horizon (min)",
                      "scale": {"domain": [5, 60]}, "axis": {"values": [5, 15, 30, 45, 60]}},
                "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}},
                "color": {"field": "set", "type": "nominal", "title": None,
                          "scale": {"domain": _groups, "range": _colors}, "legend": {"orient": "top"}},
                "strokeDash": {"field": "set", "scale": {"domain": _groups, "range": [[5, 2], [1, 0], [2, 2]]},
                               "legend": None},
                "tooltip": [
                    {"field": "set", "type": "nominal", "title": "Feature set"},
                    {"field": "minutes", "type": "quantitative", "title": "Horizon (min)"},
                    {"field": "mae", "type": "quantitative", "format": ".3f", "title": "MAE (AUD/MWh)"},
                ],
            },
        },
    }

    _importance = _details["XGBoost B"]["importance"]
    _importance_a = _details["XGBoost A"]["importance"]
    _avg_gain_b = {
        _name: 100 * sum(_row[_name] for _row in _importance) / len(_importance)
        for _name in _importance[0] if _name != "horizon_minutes"
    }
    _demand_columns = [_name for _name in _importance[0] if _name.startswith("demand_")]
    _forecast_order = list(dict.fromkeys(
        [_n for _row in _rows for _n in (_row["model_a"], _row["model_b"])] + ["Chronos-Bolt"]
    ))

    mo.vstack([
        mo.md("### Model comparison"),
        mo.md(
            f"All MAEs below use the same **{feature_b_report['common_windows']:,}** November windows. "
            "Positive improvement means lower error with demand. The two Chronos-2 runs hold "
            "the checkpoint and seven-day context fixed. Chronos-Bolt is shown as a checkpoint reference."
        ),
        mo.ui.table([
            {"Forecast": _row["model"], "A MAE": round(_row["mae_a"], 3), "B MAE": round(_row["mae_b"], 3),
             "Improvement (%)": round(_row["improvement_pct"], 2)}
            for _row in _rows
        ], selection=None),
        eda_show(feature_b_overall_spec),
        eda_show(feature_b_horizon_spec),
        mo.ui.table([
            {"Horizon (min)": _h,
             **{_n: round(_scores[_n]["mae_by_horizon"][_i], 3) for _n in _forecast_order}}
            for _i, _h in enumerate(_horizons)
        ], selection=None, page_size=len(_horizons)),
        mo.md("### Timings and coverage"),
        mo.md(
            "TabPFN fit time measures preparation of its labelled contexts. "
            "Chronos uses frozen weights. ARIMAX uses the latest eligible demand as of one hour "
            "before each target, so every demand value is available at the forecast cutoff."
        ),
        mo.ui.table([
            {"Forecast": _name, "Forecast coverage": f"{_coverage[_name]:,} / {_total:,}",
             "Fit or context prep (s)": round(_details[_name]["fit_seconds"], 4)
                 if "fit_seconds" in _details.get(_name, {}) else None,
             "Inference (s)": round(_details[_name]["inference_seconds"], 4)
                 if "inference_seconds" in _details.get(_name, {}) else None,
             "Device": _details.get(_name, {}).get("device"),
             "Peak accelerator (GiB)": round(_details[_name]["peak_accelerator_gib"], 2)
                 if "peak_accelerator_gib" in _details.get(_name, {}) else None}
            for _name in _forecast_order
        ], selection=None),
        mo.md("### XGBoost feature importance"),
        mo.md("Average share of total split gain across the 12 horizons."),
        mo.ui.table([
            {
                "Feature": _name,
                "Group": "Demand" if _name in _demand_columns else "Price or time",
                "A gain (%)": round(100 * sum(_row[_name] for _row in _importance_a) / len(_importance_a), 2)
                    if _name in _importance_a[0] else None,
                "B gain (%)": round(_avg_gain_b[_name], 2),
            }
            for _name in sorted(_avg_gain_b, key=_avg_gain_b.get, reverse=True)
        ], selection=None, page_size=len(_avg_gain_b)),
        mo.md("Demand features by horizon, as a percentage of total split gain."),
        mo.ui.table([
            {"Horizon (min)": _row["horizon_minutes"],
             "All demand features": round(100 * sum(_row[_name] for _name in _demand_columns), 2),
             **{_name: round(100 * _row[_name], 2) for _name in _demand_columns}}
            for _row in _importance
        ], selection=None, page_size=len(_horizons)),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_feature_c import REPORT_PATH as _report_path

    feature_c_report = _json.loads(_report_path.read_text())["report"] if _report_path.exists() else None
    mo.vstack([
        mo.md("## Feature Set C · Electricity supply and generation"),
        mo.md(
            "Feature Set C adds historical supply and interchange to the 16 Feature Set B inputs. "
            "The comparisons use the same November forecast windows for A, B, and C."
            if feature_c_report is not None else
            "Run `uv run python aemo_feature_c.py` to generate the supply audit and November model results."
        ),
    ])
    return (feature_c_report,)


@app.cell(hide_code=True)
def _(feature_c_report, mo):
    import json as _json
    from contextlib import closing as _closing
    from aemo_dataset import DATASET_DB as _price_db, open_dataset as _open_dataset
    from aemo_demand import DEMAND_DATASET_DB as _demand_db
    from aemo_feature_c import _split_counts
    from aemo_supply import SUPPLY_DATASET_DB as _supply_db, SUPPLY_FIELDS as _fields

    mo.stop(not _supply_db.exists())
    if feature_c_report is None:
        with _closing(_open_dataset(_supply_db)) as _connection:
            _data = _json.loads(_connection.execute("SELECT report FROM dataset_report").fetchone()[0])
            _exceptions = [
                {"prediction_at": _cutoff, "reason": _missing}
                for _cutoff, _missing in _connection.execute(
                    "SELECT prediction_at, missing_features FROM unavailable_inputs "
                    "WHERE split='validation' AND complete_target_window=1 ORDER BY prediction_at"
                )
            ]
        _counts = {"A": _split_counts(_price_db), "B": _split_counts(_demand_db)}
    else:
        _data = feature_c_report["dataset"]
        _counts = feature_c_report["rows"]
        _exceptions = feature_c_report["excluded_validation"]
    _coverage = _data["supply_coverage"]
    _meaning = {
        "available_generation": "Regional aggregate of bid generation availability",
        "dispatchable_generation": "Regional dispatch-cleared generation target",
        "scheduled_solar": "Cleared target for semi-scheduled solar units",
        "scheduled_wind": "Cleared target for semi-scheduled wind units",
        "net_interchange": "Net flow from the regional reference node. Positive is net export.",
    }

    mo.vstack([
        mo.md("### Historical supply inputs"),
        mo.md(
            "All five fields are in MW and come from historical QLD1 DISPATCHREGIONSUM reports. "
            "Generation targets describe the cleared dispatch solution. AEMO records measured output separately. "
            "Every field uses the latest eligible value, a 30-minute lag, and a mean of 12 consecutive eligible slots. "
            f"All five fields were populated across {_coverage['source_slots']:,} dispatch rows "
            f"from {_coverage['first_settlement'][:16]} to {_coverage['last_settlement'][:16]} AEST. "
            f"The availability rule excluded {_data['supply_timing']['late_updates_excluded']:,} late updates. "
            "[AEMO regional dispatch fields](https://visualisations.aemo.com.au/aemo/di-help/Content/Data_Model/MMS_Data_Model_Upgrade_Report_53.pdf#page=68)"
        ),
        mo.ui.table([
            {"Source field": _field, "Meaning": _meaning[_name]} for _name, _field in _fields.items()
        ], selection=None),
        mo.accordion({"Historical coverage and timing": mo.json({
            "coverage": _coverage, "timing": _data["supply_timing"], "source": _data["supply_source"],
        })}),
        mo.md("### Prepared datasets and exclusions"),
        mo.ui.table([
            {
                "Split": _split.title(),
                "A rows": _counts["A"][_split], "B rows": _counts["B"][_split],
                "C inputs": " × ".join(f"{_n:,}" for _n in _data[_split]["x_shape"]),
                "C targets": " × ".join(f"{_n:,}" for _n in _data[_split]["y_shape"]),
                "Missing inputs": _data[_split]["x_missing_values"],
                "Missing targets": _data[_split]["y_missing_values"],
                "Input exclusions": _data[_split]["input_skips"],
                "Additional supply exclusions": _data[_split]["supply_only_input_skips"],
                "Target-boundary exclusions": _data[_split]["target_boundary_skips"],
            } for _split in ("train", "validation")
        ], selection=None),
        mo.ui.table([
            {"Supply feature": _name, "Training windows": _count,
             "November windows": _data["validation"]["missing_by_supply_feature"][_name]}
            for _name, _count in _data["train"]["missing_by_supply_feature"].items()
        ], selection=None),
        mo.ui.table(_exceptions, selection=None),
    ])


@app.cell(hide_code=True)
def _(eda_show, feature_c_report, mo):
    mo.stop(feature_c_report is None)
    from aemo_supply import SUPPLY_NAMES as _supply_names

    _rows = feature_c_report["comparison"]
    _scores = feature_c_report["scores"]
    _runtime = feature_c_report["runtime"]
    _coverage = feature_c_report["coverage"]
    _count = feature_c_report["validation_windows"]
    _horizons = [5 * (_i + 1) for _i in range(len(_scores["AEMO"]["mae_by_horizon"]))]
    _sets = ["Feature Set A", "Feature Set B", "Feature Set C"]
    _colors = ["#697484", "#3969c5", "#8b4676", "#168170"]
    _groups = [*_sets, "AEMO"]
    _legend = {"field": "set", "type": "nominal", "title": None, "legend": {"orient": "top"}}
    _mae_axis = {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}}
    _tooltip = [
        {"field": "set", "type": "nominal", "title": "Feature set"},
        {"field": "mae", "type": "quantitative", "format": ".3f", "title": "MAE (AUD/MWh)"},
    ]
    _model_names = [_row["model"] for _row in _rows]
    _plot_models = [_row["model"] for _row in _rows if len(set(_row["versions"])) > 1]
    _order = list(dict.fromkeys([_n for _row in _rows for _n in _row["versions"]] + ["Chronos-Bolt"]))

    feature_c_overall_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Overall MAE across three feature sets on common November windows.",
        "width": "container", "height": 225,
        "data": {"values": [
            {"model": _row["model"], "set": _set, "mae": _row[_key]}
            for _row in _rows
            for _set, _key in zip(_sets, ("mae_a", "mae_b", "mae_c"), strict=True)
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "model", "type": "nominal", "sort": _model_names, "axis": {"labelAngle": 0}, "title": None},
            "xOffset": {"field": "set", "sort": _sets},
            "y": _mae_axis,
            "color": {**_legend, "scale": {"domain": _sets, "range": _colors[:3]}},
            "tooltip": [{"field": "model", "type": "nominal", "title": "Forecast"}, *_tooltip],
        },
    }
    feature_c_horizon_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE by horizon for each feature set, with AEMO on every panel.",
        "data": {"values": [
            {"model": _row["model"], "set": _set, "minutes": _minute, "mae": _mae}
            for _row in _rows if _row["model"] in _plot_models
            for _set, _name in zip(_groups, [*_row["versions"], "AEMO"], strict=True)
            for _minute, _mae in zip(_horizons, _scores[_name]["mae_by_horizon"], strict=True)
        ]},
        "facet": {"field": "model", "type": "nominal", "title": None, "sort": _plot_models},
        "columns": 2,
        "spec": {
            "width": 285, "height": 155,
            "mark": {"type": "line", "point": True, "strokeWidth": 2},
            "encoding": {
                "x": {"field": "minutes", "type": "quantitative", "title": "Forecast horizon (min)",
                      "scale": {"domain": [5, 60]}, "axis": {"values": [5, 15, 30, 45, 60]}},
                "y": _mae_axis,
                "color": {**_legend, "scale": {"domain": _groups, "range": _colors}},
                "strokeDash": {"field": "set", "scale": {"domain": _groups, "range": [[4, 2], [3, 1], [1, 0], [2, 2]]},
                               "legend": None},
                "tooltip": [{"field": "minutes", "type": "quantitative", "title": "Horizon (min)"}, *_tooltip],
            },
        },
    }

    _gain = {_set: _runtime[f"XGBoost {_set}"]["importance"] for _set in "ABC"}
    _all_features = [_key for _key in _gain["C"][0] if _key != "horizon_minutes"]
    _supply_features = [_key for _key in _all_features if _key not in _gain["B"][0]]
    _means = {
        _feature: {
            _set: round(100 * sum(_row[_feature] for _row in _entries) / len(_entries), 2)
            if _feature in _entries[0] else None
            for _set, _entries in _gain.items()
        } for _feature in _all_features
    }

    mo.vstack([
        mo.md("### A, B, and C on common windows"),
        mo.md(
            f"Every MAE uses the same **{feature_c_report['common_windows']:,}** November forecast windows. "
            "A positive percentage means lower error. Chronos-2 uses the same frozen checkpoint and seven-day "
            "context for all three runs. The per-horizon table retains Chronos-Bolt as a checkpoint reference."
        ),
        mo.ui.table([
            {"Model": _row["model"], "A MAE": round(_row["mae_a"], 3), "B MAE": round(_row["mae_b"], 3),
             "C MAE": round(_row["mae_c"], 3), "A → B (%)": round(_row["improvement_ab_pct"], 2),
             "B → C (%)": round(_row["improvement_bc_pct"], 2), "A → C (%)": round(_row["improvement_ac_pct"], 2)}
            for _row in _rows
        ], selection=None),
        eda_show(feature_c_overall_spec),
        eda_show(feature_c_horizon_spec),
        mo.ui.table([
            {"Horizon (min)": _h,
             **{_n: round(_scores[_n]["mae_by_horizon"][_i], 3) for _n in _order}}
            for _i, _h in enumerate(_horizons)
        ], selection=None, page_size=len(_horizons)),
        mo.md("### Training, inference, and coverage"),
        mo.md(
            "TabPFN preparation builds its fixed labelled context. Chronos uses only historical covariates. "
            "ARIMAX uses demand and supply eligible one hour before each forecast target. "
            "The GPU times are elapsed times and can vary with other work on the device."
        ),
        mo.ui.table([
            {
                "Forecast": _name, "Coverage": f"{_coverage[_name]:,} / {_count:,}",
                "Fit or context prep (s)": round(_runtime[_name]["fit_seconds"], 4)
                    if "fit_seconds" in _runtime.get(_name, {}) else None,
                "Inference (s)": round(_runtime[_name]["inference_seconds"], 4)
                    if "inference_seconds" in _runtime.get(_name, {}) else None,
                "Device": _runtime.get(_name, {}).get("device"),
                "Peak accelerator (GiB)": round(_runtime[_name]["peak_accelerator_gib"], 2)
                    if _runtime.get(_name, {}).get("peak_accelerator_gib") is not None else None,
            } for _name in _order
        ], selection=None, page_size=len(_order)),
        mo.md("### XGBoost feature importance"),
        mo.md("Mean percentage of total split gain across the 12 horizons."),
        mo.ui.table([
            {"Feature": _name, "Group": "Supply" if _name in _supply_features
             else "Demand" if _name.startswith("demand_") else "Price or time",
             **{f"{_set} gain (%)": _means[_name][_set] for _set in "ABC"}}
            for _name in sorted(_all_features, key=lambda _name: _means[_name]["C"], reverse=True)
        ], selection=None, page_size=16),
        mo.md("Supply groups by horizon, as a percentage of total split gain."),
        mo.ui.table([
            {"Horizon (min)": _row["horizon_minutes"],
             "All supply": round(100 * sum(_row[_name] for _name in _supply_features), 2),
             **{_group: round(100 * sum(_row[_name] for _name in _supply_features if _name.startswith(_group + "_")), 2)
                for _group in _supply_names}}
            for _row in _gain["C"]
        ], selection=None, page_size=len(_horizons)),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_dataset import DATASET_DB as _dataset_db

    _test_report_path = _dataset_db.with_name("test_evaluation.json")
    test_evaluation_report = (
        _json.loads(_test_report_path.read_text())["report"] if _test_report_path.exists() else None
    )
    mo.vstack([
        mo.md("## 11 · Independent test evaluation (1–6 December 2026)"),
        mo.md(
            "Locked Feature Set C configurations for **Chronos-2** (frozen weights, 7-day rolling context) "
            "and **XGBoost** (refit on the most recent 90 days through 30 November) are evaluated on the "
            "held-out December test period without retraining or post-hoc configuration changes."
            if test_evaluation_report is not None else
            "Run `uv run python aemo_test_evaluation.py` to generate the independent December test evaluation."
        ),
    ])
    return (test_evaluation_report,)


@app.cell(hide_code=True)
def _(eda_show, mo, test_evaluation_report):
    mo.stop(test_evaluation_report is None)

    _period = test_evaluation_report["period"]
    _scores = test_evaluation_report["scores"]
    _improvements = test_evaluation_report["improvement_vs_aemo_pct"]
    _coverage = test_evaluation_report["coverage"]
    _runtime = test_evaluation_report["runtime"]
    _daily = test_evaluation_report["daily"]
    _issue = test_evaluation_report["issue_time_comparison"]
    _xgb = _runtime["XGBoost C"]
    _chronos = _runtime["Chronos-2 C"]
    _order = ["Chronos-2 C", "XGBoost C", "Persistence", "AEMO"]
    _colors = ["#8b4676", "#3969c5", "#697484", "#168170"]
    _horizons = [5 * (_i + 1) for _i in range(len(_scores["AEMO"]["mae_by_horizon"]))]
    _mae_axis = {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}}

    test_overall_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Overall December test MAE on identical forecast windows.",
        "width": "container", "height": 220,
        "data": {"values": [
            {"model": _name, "mae": _scores[_name]["overall_mae"], "imp": _improvements[_name]["overall_pct"]}
            for _name in _order
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "model", "type": "nominal", "sort": _order, "axis": {"labelAngle": 0}, "title": None},
            "y": _mae_axis,
            "color": {"field": "model", "type": "nominal", "scale": {"domain": _order, "range": _colors}, "legend": None},
            "tooltip": [
                {"field": "model", "type": "nominal", "title": "Model"},
                {"field": "mae", "type": "quantitative", "format": ".3f", "title": "Overall MAE (AUD/MWh)"},
                {"field": "imp", "type": "quantitative", "format": "+.2f", "title": "vs AEMO (%)"},
            ],
        },
    }
    test_horizon_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "December test MAE across all 12 five-minute forecast horizons.",
        "width": "container", "height": 240,
        "data": {"values": [
            {"model": _name, "minutes": _minute, "mae": _mae}
            for _name in _order
            for _minute, _mae in zip(_horizons, _scores[_name]["mae_by_horizon"], strict=True)
        ]},
        "mark": {"type": "line", "point": True, "strokeWidth": 2},
        "encoding": {
            "x": {"field": "minutes", "type": "quantitative", "title": "Forecast horizon (min)",
                  "scale": {"domain": [5, 60]}, "axis": {"values": [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]}},
            "y": _mae_axis,
            "color": {"field": "model", "type": "nominal", "title": None,
                      "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
            "strokeDash": {"field": "model", "scale": {"domain": _order, "range": [[1, 0], [1, 0], [4, 2], [2, 2]]},
                           "legend": None},
            "tooltip": [
                {"field": "model", "type": "nominal", "title": "Model"},
                {"field": "minutes", "type": "quantitative", "title": "Horizon (min)"},
                {"field": "mae", "type": "quantitative", "format": ".3f", "title": "MAE (AUD/MWh)"},
            ],
        },
    }
    test_daily_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Daily MAE across 1–6 December 2026 on identical forecast windows.",
        "width": "container", "height": 240,
        "data": {"values": [
            {"date": _row["date"], "model": _name, "mae": _row["mae"][_name], "windows": _row["windows"]}
            for _row in _daily
            for _name in _order
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "date", "type": "nominal", "axis": {"labelAngle": 0}, "title": "Target date (AEST)"},
            "xOffset": {"field": "model", "sort": _order},
            "y": _mae_axis,
            "color": {"field": "model", "type": "nominal", "title": None,
                      "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
            "tooltip": [
                {"field": "date", "type": "nominal", "title": "Date"},
                {"field": "model", "type": "nominal", "title": "Model"},
                {"field": "mae", "type": "quantitative", "format": ".3f", "title": "Daily MAE (AUD/MWh)"},
                {"field": "windows", "type": "quantitative", "title": "Windows"},
            ],
        },
    }

    mo.vstack([
        mo.md("### Locked configurations and test window"),
        mo.md(
            f"Evaluated on **{_period['common_windows']:,}** common 12-step forecast windows "
            f"(origins `{_period['first_origin'][:16]}` to `{_period['last_origin'][:16]}` AEST, "
            f"targets `{_period['test_start_target'][:16]}` to `{_period['test_end_target'][:16]}` AEST). "
            f"**XGBoost C** was refit on **{_xgb['training_windows']:,}** eligible 90-day windows "
            f"(`{_xgb['first_training_origin'][:16]}` to `{_xgb['last_training_origin'][:16]}` AEST; "
            f"excluded {_xgb['excluded_unavailable_target_windows']} window whose 60-minute target was not "
            f"available by `{_xgb['training_cutoff'][:16]}`; latest training target ready at "
            f"`{_xgb['max_training_target_ready_at'][:19]}`). "
            f"**Chronos-2 C** retained frozen `{_chronos['checkpoint']}` weights (`{_chronos['revision'][:12]}`) "
            f"with a {_chronos['context_days']}-day ({_chronos['context_slots']:,}-slot) rolling context."
        ),
        mo.md("### Overall performance, coverage, and runtime"),
        mo.ui.table([
            {
                "Model": _name,
                "Overall MAE (AUD/MWh)": round(_scores[_name]["overall_mae"], 3),
                "vs AEMO (%)": round(_improvements[_name]["overall_pct"], 2),
                "Coverage": f"{_coverage[_name]:,} / {_period['eligible_test_windows']:,}",
                "Train (s)": round(_runtime[_name]["fit_seconds"], 4)
                    if _runtime[_name].get("fit_seconds") is not None else None,
                "Inference (s)": round(_runtime[_name]["inference_seconds"], 4)
                    if _runtime[_name].get("inference_seconds") is not None else None,
                "Device": _runtime[_name].get("device"),
            } for _name in _order
        ], selection=None),
        eda_show(test_overall_spec),
        mo.md("### MAE by forecast horizon (5–60 minutes)"),
        eda_show(test_horizon_spec),
        mo.ui.table([
            {
                "Horizon (min)": _h,
                **{_name: round(_scores[_name]["mae_by_horizon"][_i], 3) for _name in _order},
                "Chronos-2 C vs AEMO (%)": round(_improvements["Chronos-2 C"]["by_horizon_pct"][_i], 2),
                "XGBoost C vs AEMO (%)": round(_improvements["XGBoost C"]["by_horizon_pct"][_i], 2),
            } for _i, _h in enumerate(_horizons)
        ], selection=None, page_size=len(_horizons)),
        mo.md("### Daily MAE consistency (1–6 December 2026)"),
        eda_show(test_daily_spec),
        mo.ui.table([
            {
                "Date (AEST)": _row["date"],
                "Windows": _row["windows"],
                **{_name: round(_row["mae"][_name], 3) for _name in _order},
                "Chronos-2 C vs AEMO (%)": round(_row["improvement_vs_aemo_pct"]["Chronos-2 C"], 2),
                "XGBoost C vs AEMO (%)": round(_row["improvement_vs_aemo_pct"]["XGBoost C"], 2),
            } for _row in _daily
        ], selection=None),
        mo.md("### Forecast issue-time differences and comparison fairness"),
        mo.md(
            f"- **AEMO issue offset after nominal cutoff:** min **{_issue['aemo_issue_offset_seconds']['min']} s**, "
            f"median **{_issue['aemo_issue_offset_seconds']['median']} s**, "
            f"mean **{_issue['aemo_issue_offset_seconds']['mean']} s**, "
            f"max **{_issue['aemo_issue_offset_seconds']['max']} s**.\n"
            f"- **Model availability rule:** {_issue['model_availability_rule']}\n"
            f"- **Fairness implications:** {_issue['fairness_implications']}"
        ),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_dataset import DATASET_DB as _dataset_db

    _ea_path = _dataset_db.with_name("error_analysis.json")
    error_analysis_report = _json.loads(_ea_path.read_text()) if _ea_path.exists() else None
    mo.vstack([
        mo.md("## 12 · Error analysis (1–6 December 2026)"),
        mo.md(
            "Diagnostic error analysis of the existing December test forecasts without retraining or "
            "modifying any model. All regime, hourly, volatility, December 3, and 5-minute diagnostics "
            "use the same **1,634** common forecast windows (**19,608** target-step predictions)."
            if error_analysis_report is not None else
            "Run `uv run python aemo_error_analysis.py` to generate the Task 12 error analysis report."
        ),
    ])
    return (error_analysis_report,)


@app.cell(hide_code=True)
def _(eda_show, error_analysis_report, mo):
    mo.stop(error_analysis_report is None)

    _regimes = error_analysis_report["price_regimes"]
    _hourly = error_analysis_report["hourly_patterns"]["by_hour"]
    _vol_step = error_analysis_report["volatility"]["by_step_change"]
    _vol_range = error_analysis_report["volatility"]["by_window_range"]
    _meta = error_analysis_report["metadata"]
    _order = ["Chronos-2 C", "XGBoost C", "Persistence", "AEMO"]
    _colors = ["#8b4676", "#3969c5", "#697484", "#168170"]
    _regime_order = [_r["regime"] for _r in _regimes]
    _step_order = [_r["bucket"] for _r in _vol_step]

    ea_regime_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE by actual price regime across December test predictions.",
        "width": "container", "height": 230,
        "data": {"values": [
            {"regime": _r["regime"], "model": _m, "mae": _r["mae"][_m], "share": _r["error_contribution_pct"][_m]}
            for _r in _regimes for _m in _order if _r["mae"][_m] is not None
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "regime", "type": "nominal", "sort": _regime_order, "axis": {"labelAngle": 0}, "title": "Actual price regime (AUD/MWh)"},
            "xOffset": {"field": "model", "sort": _order},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)"},
            "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
            "tooltip": [
                {"field": "regime", "type": "nominal", "title": "Regime"},
                {"field": "model", "type": "nominal", "title": "Model"},
                {"field": "mae", "type": "quantitative", "format": ".2f", "title": "MAE (AUD/MWh)"},
                {"field": "share", "type": "quantitative", "format": ".1f", "title": "Error share (%)"},
            ],
        },
    }

    ea_hourly_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE by AEST target hour of day across 1–6 December 2026.",
        "width": "container", "height": 240,
        "data": {"values": [
            {"hour": _r["hour_aest"], "model": _m, "mae": _r["mae"][_m], "price": _r["mean_actual_price"]}
            for _r in _hourly for _m in _order if _r["mae"][_m] is not None
        ]},
        "mark": {"type": "line", "point": True, "strokeWidth": 2},
        "encoding": {
            "x": {"field": "hour", "type": "quantitative", "title": "Target hour of day (AEST)", "scale": {"domain": [0, 23]}, "axis": {"values": list(range(0, 24, 2))}},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)"},
            "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
            "strokeDash": {"field": "model", "scale": {"domain": _order, "range": [[1, 0], [1, 0], [4, 2], [2, 2]]}, "legend": None},
            "tooltip": [
                {"field": "hour", "type": "quantitative", "title": "Hour (AEST)"},
                {"field": "model", "type": "nominal", "title": "Model"},
                {"field": "mae", "type": "quantitative", "format": ".2f", "title": "MAE (AUD/MWh)"},
                {"field": "price", "type": "quantitative", "format": ".1f", "title": "Mean actual (AUD/MWh)"},
            ],
        },
    }

    ea_volatility_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE by 5-minute actual price change |ΔP| bucket.",
        "width": "container", "height": 220,
        "data": {"values": [
            {"bucket": _r["bucket"], "model": _m, "mae": _r["mae"][_m]}
            for _r in _vol_step for _m in _order if _r["mae"][_m] is not None
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "bucket", "type": "nominal", "sort": _step_order, "axis": {"labelAngle": 0}, "title": "5-minute |ΔP| (AUD/MWh)"},
            "xOffset": {"field": "model", "sort": _order},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)"},
            "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
        },
    }

    mo.vstack([
        mo.md("### 1. Price regimes"),
        mo.md(
            f"December actual prices ranged from **{_meta['december_price_min']:.2f}** to **{_meta['december_price_max']:.2f} AUD/MWh** "
            f"({_meta['intervals_ge_300']} intervals reached >= 300 AUD/MWh). Normal prices (0–150 AUD/MWh) represent 69.0% of samples "
            "and ~70% of total error, where both Chronos-2 C and XGBoost C beat AEMO by ~15%. In negative prices (< 0), "
            "Chronos-2 C (+28.8%) and XGBoost C (+21.5%) also substantially outperform AEMO. AEMO leads in spikes (>= 250 AUD/MWh, 1.3% of samples)."
        ),
        mo.ui.table([
            {
                "Regime": _r["regime"],
                "Samples": _r["samples"],
                "Share (%)": round(_r["sample_share_pct"], 1),
                "Chronos-2 C MAE": round(_r["mae"]["Chronos-2 C"], 2),
                "Chronos Err (%)": round(_r["error_contribution_pct"]["Chronos-2 C"], 1),
                "XGBoost C MAE": round(_r["mae"]["XGBoost C"], 2),
                "XGB Err (%)": round(_r["error_contribution_pct"]["XGBoost C"], 1),
                "Persistence MAE": round(_r["mae"]["Persistence"], 2),
                "AEMO MAE": round(_r["mae"]["AEMO"], 2),
                "AEMO Err (%)": round(_r["error_contribution_pct"]["AEMO"], 1),
            } for _r in _regimes
        ], selection=None),
        eda_show(ea_regime_spec),
        mo.md("### 2. Temporal patterns and price volatility"),
        mo.md(
            f"- **Both ML models beat AEMO (15 of 24 hours):** hours `{error_analysis_report['hourly_patterns']['both_beat_aemo_hours']}` "
            "(strongest gains during morning solar ramp 05–06h, midday negative-price trough 11–14h, and afternoon ramp 16–17h).\n"
            f"- **Both ML models trail AEMO (6 of 24 hours):** hours `{error_analysis_report['hourly_patterns']['both_trail_aemo_hours']}` "
            "(concentrated in the 18–21h evening peak and midnight 00h)."
        ),
        eda_show(ea_hourly_spec),
        eda_show(ea_volatility_spec),
        mo.ui.table([
            {
                "60-min Window Range (AUD/MWh)": _r["bucket"],
                "Windows": _r["windows"],
                "Chronos-2 C": round(_r["mae"]["Chronos-2 C"], 2),
                "XGBoost C": round(_r["mae"]["XGBoost C"], 2),
                "Persistence": round(_r["mae"]["Persistence"], 2),
                "AEMO": round(_r["mae"]["AEMO"], 2),
                "Chronos vs AEMO (%)": round(_r["vs_aemo_pct"]["Chronos-2 C"], 1),
                "XGB vs AEMO (%)": round(_r["vs_aemo_pct"]["XGBoost C"], 1),
            } for _r in _vol_range
        ], selection=None),
    ])


@app.cell(hide_code=True)
def _(eda_show, error_analysis_report, mo):
    mo.stop(error_analysis_report is None)

    _dec3 = error_analysis_report["december_3"]
    _window_series = [_row for _row in _dec3["dec3_series"] if "14:00" <= _row["time_hm"] <= "21:30"]
    _price_series = []
    for _row in _window_series:
        for _lbl, _key in (("Actual", "actual_price"), ("Chronos-2 C (30m)", "chronos_30m"), ("XGBoost C (30m)", "xgb_30m"), ("AEMO (30m)", "aemo_30m")):
            if _row[_key] is not None:
                _price_series.append({"timestamp": _row["timestamp"], "series": _lbl, "price": _row[_key]})

    _supply_series = []
    for _row in _window_series:
        for _lbl, _key in (
            ("Demand", "demand_mw"),
            ("Available Gen", "available_generation_mw"),
            ("Scheduled Solar", "scheduled_solar_mw"),
            ("Scheduled Wind", "scheduled_wind_mw"),
            ("Net Interchange", "net_interchange_mw"),
        ):
            _supply_series.append({"timestamp": _row["timestamp"], "metric": _lbl, "mw": _row[_key]})

    ea_dec3_price_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Actual vs 30-minute predicted prices on 3 December (14:00–21:30 AEST).",
        "width": "container", "height": 250,
        "data": {"values": _price_series},
        "mark": {"type": "line", "strokeWidth": 2},
        "encoding": {
            "x": {"field": "timestamp", "type": "temporal", "title": "3 December 2026 (AEST)", "axis": {"format": "%H:%M"}},
            "y": {"field": "price", "type": "quantitative", "title": "Price (AUD/MWh)"},
            "color": {
                "field": "series", "type": "nominal", "title": None, "legend": {"orient": "top"},
                "scale": {
                    "domain": ["Actual", "Chronos-2 C (30m)", "XGBoost C (30m)", "AEMO (30m)"],
                    "range": ["#111827", "#8b4676", "#3969c5", "#168170"],
                },
            },
            "strokeDash": {
                "field": "series", "legend": None,
                "scale": {
                    "domain": ["Actual", "Chronos-2 C (30m)", "XGBoost C (30m)", "AEMO (30m)"],
                    "range": [[1, 0], [1, 0], [4, 2], [2, 2]],
                },
            },
        },
    }

    ea_dec3_supply_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Demand and supply variables during the 3 December evening price surge (14:00–21:30 AEST).",
        "width": "container", "height": 240,
        "data": {"values": _supply_series},
        "mark": {"type": "line", "strokeWidth": 2},
        "encoding": {
            "x": {"field": "timestamp", "type": "temporal", "title": "3 December 2026 (AEST)", "axis": {"format": "%H:%M"}},
            "y": {"field": "mw", "type": "quantitative", "title": "Power (MW)"},
            "color": {"field": "metric", "type": "nominal", "title": None, "legend": {"orient": "top"}},
        },
    }

    mo.vstack([
        mo.md("### 3. December 3 investigation"),
        mo.ui.table([
            {
                "Date": _r["date"],
                "Mean Price": round(_r["price_mean"], 1),
                "Max Price": round(_r["price_max"], 1),
                "Slots >= 200": _r["intervals_ge_200"],
                "Peak Demand (MW)": round(_r["demand_max_mw"], 0),
                "Min Reserve (MW)": round(_r["reserve_margin_min_mw"], 0),
                "Max Net Export (MW)": round(_r["net_interchange_max_mw"], 0),
                "Mean |ΔP|": round(_r["step_change_mean"], 2),
            } for _r in _dec3["daily_market"]
        ], selection=None),
        eda_show(ea_dec3_price_spec),
        eda_show(ea_dec3_supply_spec),
        mo.md("**Observed relationships (directly supported by data):**\n" + "\n".join(f"- {_item}" for _item in _dec3["observed_relationships"])),
        mo.md("**Suspected causes (not directly observable in our QLD1 dataset):**\n" + "\n".join(f"- {_item}" for _item in _dec3["suspected_causes"])),
        mo.md("**Largest December 3 forecast error windows (top 10):**"),
        mo.ui.table([
            {
                "Origin (AEST)": _r["origin"][:16],
                "Actual Range": f"{_r['actual_min']:.1f}–{_r['actual_max']:.1f}",
                "Demand (MW)": round(_r["demand_mw"], 0),
                "Solar (MW)": round(_r["solar_mw"], 0),
                "Net Export (MW)": round(_r["net_interchange_mw"], 0),
                "Chronos-2 C": round(_r["mae"]["Chronos-2 C"], 1),
                "XGBoost C": round(_r["mae"]["XGBoost C"], 1),
                "AEMO": round(_r["mae"]["AEMO"], 1),
            } for _r in _dec3["top_error_windows"]
        ], selection=None),
    ])


@app.cell(hide_code=True)
def _(eda_show, error_analysis_report, mo):
    mo.stop(error_analysis_report is None)

    _fm = error_analysis_report["five_minute_discrepancy"]
    _decomp = _fm["gap_decomposition_vs_persistence"]
    _sum = error_analysis_report["summary"]

    ea_5m_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "5-minute horizon MAE comparison including unbuffered persistence diagnostic.",
        "width": "container", "height": 210,
        "data": {"values": [
            {"model": _k, "mae": _v} for _k, _v in _fm["mae_5m"].items()
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        "encoding": {
            "x": {"field": "model", "type": "nominal", "sort": ["Persistence", "Chronos-2 C", "XGBoost C", "Unbuffered Persistence (origin)", "AEMO"], "axis": {"labelAngle": -15}, "title": None},
            "y": {"field": "mae", "type": "quantitative", "title": "5-minute MAE (AUD/MWh)"},
            "color": {"field": "model", "type": "nominal", "legend": None},
        },
    }

    mo.vstack([
        mo.md("### 4. Five-minute forecast discrepancy"),
        mo.md(
            f"- **Availability lag:** Under `ready = max(slot, LASTCHANGED + 300 s)`, the interval ending at `origin` was eligible "
            f"**{_fm['origin_slot_eligible_at_origin']} / {_fm['windows']:,}** times (median delay **+{_fm['origin_ready_delay_seconds']['median']:.0f} s** past `origin`), "
            "so our models' latest eligible price is `origin - 5m`.\n"
            f"- **Lag vs non-lag decomposition:** Removing that 5-minute lag (`Persistence` {_fm['mae_5m']['Persistence']:.3f} → `Unbuffered Persistence` {_fm['mae_5m']['Unbuffered Persistence (origin)']:.3f}) "
            f"explains **{_decomp['availability_lag_share_pct']:.1f}%** ({_decomp['availability_lag_component_aud_mwh']:.3f} AUD/MWh) of the gap to AEMO ({_fm['mae_5m']['AEMO']:.3f}). "
            f"The remaining **{_decomp['residual_non_lag_share_pct']:.1f}%** ({_decomp['residual_non_lag_component_aud_mwh']:.3f} AUD/MWh) persists even when `actual(origin)` is known.\n"
            "- **Why timing alone does not explain it:** AEMO's 5-minute edge is largest at the *shortest* issue offsets (37–42 s: 4.10 vs 8.23 unbuffered persistence) and disappears at 50–89 s (8.70 vs 7.12). "
            "By regime, AEMO's non-lag edge is concentrated in High (3.65 vs 17.62) and Spike (3.77 vs 15.48) intervals, reflecting live NEMDE bid-stack, SCADA, and constraint visibility."
        ),
        eda_show(ea_5m_spec),
        mo.ui.table([
            {
                "AEMO Issue Offset": _r["offset_bucket"],
                "Windows": _r["windows"],
                "Chronos-2 C": round(_r["mae_5m"]["Chronos-2 C"], 2),
                "XGBoost C": round(_r["mae_5m"]["XGBoost C"], 2),
                "Persistence": round(_r["mae_5m"]["Persistence"], 2),
                "Unbuffered Pers.": round(_r["mae_5m"]["Unbuffered Persistence"], 2),
                "AEMO": round(_r["mae_5m"]["AEMO"], 2),
            } for _r in _fm["by_issue_offset"]
        ], selection=None),
        mo.ui.table([
            {
                "5-min Price Regime": _r["regime"],
                "Windows": _r["windows"],
                "Chronos-2 C": round(_r["mae_5m"]["Chronos-2 C"], 2),
                "XGBoost C": round(_r["mae_5m"]["XGBoost C"], 2),
                "Persistence": round(_r["mae_5m"]["Persistence"], 2),
                "Unbuffered Pers.": round(_r["mae_5m"]["Unbuffered Persistence"], 2),
                "AEMO": round(_r["mae_5m"]["AEMO"], 2),
            } for _r in _fm["by_price_regime_5m"]
        ], selection=None),
        mo.md("### 5. Summary: strengths, weaknesses, limitations & next steps"),
        mo.ui.table(_sum["model_comparison"], selection=None),
        mo.md("**Limitations:**\n" + "\n".join(f"- {_item}" for _item in _sum["limitations"])),
        mo.md("**Potential future improvements:**\n" + "\n".join(f"- {_item}" for _item in _sum["future_improvements"])),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_dataset import DATASET_DB as _dataset_db

    _sp_path = _dataset_db.with_name("spike_precursors.json")
    spike_precursor_report = _json.loads(_sp_path.read_text()) if _sp_path.exists() else None
    mo.vstack([
        mo.md("## 13 · Price spike precursor analysis (>= 250 AUD/MWh)"),
        mo.md(
            "Discovery of statistically significant early-warning signals 5–60 minutes before spike onset "
            "(>= 250 AUD/MWh) using strictly as-of training data (Oct 2021–Oct 2026) and out-of-time verification "
            "without using December data or training new models."
            if spike_precursor_report is not None else
            "Run `uv run python aemo_spike_precursors.py` to generate the Task 13 precursor analysis."
        ),
    ])
    return (spike_precursor_report,)


@app.cell(hide_code=True)
def _(eda_show, mo, spike_precursor_report):
    mo.stop(spike_precursor_report is None)

    _ev = spike_precursor_report["events_summary"]
    _ranked = spike_precursor_report["ranked_precursors"]
    _corrs = spike_precursor_report["train_correlations"]
    _nl = spike_precursor_report["nonlinear_thresholds_30m"]
    _label_order = [_r["label"] for _r in _ranked]

    sp_heatmap_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Spearman correlation with future spike occurrence (>= 250 AUD/MWh) across horizons on non-spiking origins.",
        "width": "container", "height": 380,
        "data": {"values": [
            {"label": _r["label"], "lead": f"{_r['lead_min']} min", "spearman": _r["spearman_occ"], "pearson": _r["pearson_occ"], "q": _r["fdr_q_value"]}
            for _r in _corrs
        ]},
        "mark": "rect",
        "encoding": {
            "x": {"field": "lead", "type": "nominal", "sort": ["5 min", "15 min", "30 min", "60 min"], "axis": {"labelAngle": 0}, "title": "Lead time before target"},
            "y": {"field": "label", "type": "nominal", "sort": _label_order, "title": None},
            "color": {"field": "spearman", "type": "quantitative", "title": "Spearman r", "scale": {"scheme": "redblue", "domain": [-0.25, 0.25]}},
            "tooltip": [
                {"field": "label", "type": "nominal", "title": "Precursor"},
                {"field": "lead", "type": "nominal", "title": "Lead"},
                {"field": "spearman", "type": "quantitative", "format": "+.3f", "title": "Spearman r"},
                {"field": "pearson", "type": "quantitative", "format": "+.3f", "title": "Pearson r"},
                {"field": "q", "type": "quantitative", "format": ".2e", "title": "FDR q-value"},
            ],
        },
    }

    _nl_rows = []
    _q_order = ["<p5", "p5–p10", "p10–p25", "p25–p50", "p50–p75", "p75–p90", "p90–p95", ">=p95"]
    for _name, _info in _nl.items():
        for _b in _info["bins"]:
            _nl_rows.append({"precursor": _info["label"], "quantile": _b["quantile"], "rate": _b["spike_rate_pct"], "lift": _b["lift"]})

    sp_nonlinear_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "30-minute spike onset probability across tail-resolved quantiles for the top 6 precursors.",
        "data": {"values": _nl_rows},
        "facet": {"field": "precursor", "type": "nominal", "title": None},
        "columns": 3,
        "spec": {
            "width": 185, "height": 135,
            "mark": {"type": "bar", "color": "#8b4676", "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
            "encoding": {
                "x": {"field": "quantile", "type": "nominal", "sort": _q_order, "axis": {"labelAngle": -35}, "title": None},
                "y": {"field": "rate", "type": "quantitative", "title": "30m spike rate (%)"},
                "tooltip": [
                    {"field": "quantile", "type": "nominal", "title": "Quantile"},
                    {"field": "rate", "type": "quantitative", "format": ".2f", "title": "Spike rate (%)"},
                    {"field": "lift", "type": "quantitative", "format": ".2f", "title": "Lift vs base"},
                ],
            },
        },
    }

    mo.vstack([
        mo.md("### 1. Spike events & verification splits"),
        mo.md(
            f"- **Training (Oct 2021–Oct 2026):** **{_ev['train']['spike_intervals']:,}** intervals >= 250 AUD/MWh grouped into "
            f"**{_ev['train']['total_events']:,}** consecutive events (**{_ev['train']['fresh_isolated_onsets']:,}** fresh isolated onsets with >= 60m cooldown; "
            f"median duration **{_ev['train']['median_duration_min']:.0f} min**, median peak **{_ev['train']['median_peak_price']:.1f}** AUD/MWh).\n"
            f"- **Out-of-time verification:** {_ev['november_validation']['verification_note']}"
        ),
        mo.md("### 2. Ranked spike precursors (day-clustered matched tests, BH-FDR corrected)"),
        mo.ui.table([
            {
                "Rank": _r["rank"],
                "Precursor": _r["label"],
                "d (5m)": round(_r["train_d_5m"], 2),
                "d (15m)": round(_r["train_d_15m"], 2),
                "d (30m)": round(_r["train_d_30m"], 2),
                "d (60m)": round(_r["train_d_60m"], 2),
                "FDR q (30m)": f"{_r['train_fdr_q_30m']:.1e}",
                "Spearman (30m)": round(_r["train_spearman_occ_30m"], 3),
                "Recent 12m d": round(_r["recent_12m_d_30m"], 2) if _r["recent_12m_d_30m"] is not None else None,
                "Nov >=200 d": round(_r["nov_200_d_30m"], 2) if _r["nov_200_d_30m"] is not None else None,
                "Persists": "Yes" if (_r["recent_same_sign"] and _r["nov_200_same_sign"]) else "Partial/No",
            } for _r in _ranked
        ], selection=None, page_size=20),
        mo.md("### 3. Correlation heatmap across horizons (non-spiking origins)"),
        eda_show(sp_heatmap_spec),
        mo.md("### 4. Nonlinear quantile thresholds (30-minute spike onset probability; base rate 2.42%)"),
        eda_show(sp_nonlinear_spec),
    ])


@app.cell(hide_code=True)
def _(eda_show, mo, spike_precursor_report):
    mo.stop(spike_precursor_report is None)

    _traj = spike_precursor_report["event_trajectories"]
    _rec = spike_precursor_report["causality_and_data_recommendations"]

    _traj_rows = []
    for _r in _traj:
        _traj_rows.append({"variable": f"{_r['label']} ({_r['unit']})", "offset": _r["offset_min"], "series": "Pre-spike median", "value": _r["pre_spike_median"]})
        _traj_rows.append({"variable": f"{_r['label']} ({_r['unit']})", "offset": _r["offset_min"], "series": "Matched control median", "value": _r["control_median"]})

    sp_traj_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Event-aligned trajectories (-60m to +15m around spike onset) vs (month, hour)-matched non-spike controls.",
        "data": {"values": _traj_rows},
        "facet": {"field": "variable", "type": "nominal", "title": None},
        "columns": 2,
        "resolve": {"scale": {"y": "independent"}},
        "spec": {
            "width": 285, "height": 145,
            "mark": {"type": "line", "point": True, "strokeWidth": 2},
            "encoding": {
                "x": {"field": "offset", "type": "quantitative", "title": "Minutes relative to spike onset (0 = onset)", "axis": {"values": [-60, -45, -30, -15, 0, 15]}},
                "y": {"field": "value", "type": "quantitative", "title": None, "scale": {"zero": False}},
                "color": {"field": "series", "type": "nominal", "title": None, "legend": {"orient": "top"}, "scale": {"domain": ["Pre-spike median", "Matched control median"], "range": ["#c2410c", "#64748b"]}},
                "strokeDash": {"field": "series", "legend": None, "scale": {"domain": ["Pre-spike median", "Matched control median"], "range": [[1, 0], [4, 2]]}},
            },
        },
    }

    mo.vstack([
        mo.md("### 5. Event-aligned behaviour before spike onset (−60 to +15 minutes)"),
        eda_show(sp_traj_spec),
        mo.md("### 6. Correlation vs causation & recommended additional data"),
        mo.md("**Distinguishing correlation from causation:**\n" + "\n".join(f"- {_item}" for _item in _rec["correlation_vs_causation"])),
        mo.md("**Recommended data acquisitions (where existing QLD1 aggregates are insufficient):**\n" + "\n".join(f"- {_item}" for _item in _rec["recommended_data_acquisitions"])),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_dataset import DATASET_DB as _dataset_db

    _sa_path = _dataset_db.with_name("spike_aware_validation.json")
    spike_aware_report = _json.loads(_sa_path.read_text()) if _sa_path.exists() else None
    mo.vstack([
        mo.md("## 14 · Spike-aware forecasting (Aug–Nov 2025 validation)"),
        mo.md(
            "Validation-only evaluation of precursor feature engineering (Exp 1), per-target spike-weighted training (Exp 2), "
            "and their combination (Exp 3) on a spike-rich chronological split (Aug–Nov 2025; 34,219 windows, 72 fresh spike onsets). "
            "The reserved historical test set (Aug–Oct 2026) and December 2026 remain completely untouched."
            if spike_aware_report is not None else
            "Run `uv run python aemo_spike_aware.py` to generate the Task 14 validation report."
        ),
    ])
    return (spike_aware_report,)


@app.cell(hide_code=True)
def _(eda_show, mo, spike_aware_report):
    mo.stop(spike_aware_report is None)

    _order = ["AEMO", "Persistence", "Original XGBoost", "Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined"]
    _colors = ["#168170", "#697484", "#3969c5", "#0284c7", "#d97706", "#8b4676"]
    _scores = spike_aware_report["scores"]
    _regimes = spike_aware_report["regimes"]
    _det = spike_aware_report["detection"]
    _rt = spike_aware_report["runtime"]
    _vol = spike_aware_report["volatility"]
    _unc = spike_aware_report["uncertainty"]
    _horizons = [5 * (_i + 1) for _i in range(12)]
    _reg_by_model = {
        _m: {_r["regime"]: _r["mae"][_m] for _r in _regimes}
        for _m in _order
    }
    _ext_vol = _vol["by_window_range"][-1]["mae"]

    sa_regime_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE by price regime across Experiments 0–3 on Spike Validation (Aug–Nov 2025).",
        "width": "container", "height": 235,
        "data": {"values": [
            {"regime": _r["regime"], "model": _m, "mae": _r["mae"][_m]}
            for _r in _regimes for _m in _order
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
        "encoding": {
            "x": {"field": "regime", "type": "nominal", "sort": [_r["regime"] for _r in _regimes], "axis": {"labelAngle": 0}, "title": None},
            "xOffset": {"field": "model", "sort": _order},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)"},
            "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
        },
    }

    sa_horizon_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "MAE across all 12 forecast horizons on Spike Validation (Aug–Nov 2025).",
        "width": "container", "height": 240,
        "data": {"values": [
            {"model": _m, "minutes": _h, "mae": _scores[_m]["mae_by_horizon"][_i]}
            for _m in _order for _i, _h in enumerate(_horizons)
        ]},
        "mark": {"type": "line", "point": True, "strokeWidth": 2},
        "encoding": {
            "x": {"field": "minutes", "type": "quantitative", "title": "Forecast horizon (min)", "scale": {"domain": [5, 60]}, "axis": {"values": _horizons}},
            "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}},
            "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
            "strokeDash": {"field": "model", "scale": {"domain": _order, "range": [[2, 2], [4, 2], [4, 2], [1, 0], [1, 0], [1, 0]]}, "legend": None},
        },
    }

    mo.vstack([
        mo.md("### 1. Experiment comparison table (Aug–Nov 2025, 34,219 common windows)"),
        mo.ui.table([
            {
                "Model": _m,
                "Overall MAE": round(_scores[_m]["overall_mae"], 3),
                "RMSE": round(_det[_m]["rmse"], 2),
                "Normal MAE": round(_reg_by_model[_m]["Normal (0–150)"], 2),
                "High MAE": round(_reg_by_model[_m]["High (150–250)"], 2),
                "Spike MAE": round(_reg_by_model[_m]["Spike (>= 250)"], 2),
                "Extreme Vol MAE": round(_ext_vol[_m], 2),
                "Spike Prec": round(_det[_m]["precision"], 3),
                "Spike Rec": round(_det[_m]["recall"], 3),
                "FPR (%)": round(100 * _det[_m]["false_positive_rate"], 2),
                "Fit (s)": round(_rt[_m]["fit_seconds"], 2) if _rt[_m]["fit_seconds"] is not None else None,
            } for _m in _order
        ], selection=None),
        eda_show(sa_regime_spec),
        eda_show(sa_horizon_spec),
        mo.md("### 2. Experiment 2 target-weight selection & day-clustered paired uncertainty"),
        mo.ui.table([
            {
                "Weight Config": _k,
                "Selected": "Yes" if _k == spike_aware_report["exp2_weight_selection"]["selected"] else "",
                "Overall MAE": round(_v["overall_mae"], 3),
                "Normal MAE": round(_v["normal_mae"], 2),
                "Spike MAE": round(_v["spike_mae"], 2),
                "Precision": round(_v["precision"], 3),
                "Recall": round(_v["recall"], 3),
                "FPR (%)": round(100 * _v["false_positive_rate"], 2),
            } for _k, _v in spike_aware_report["exp2_weight_selection"]["trials"].items()
        ], selection=None),
        mo.ui.table([
            {
                "Comparison": f"{_m} vs Original (Overall)",
                "Days": _unc[_m]["vs_original_overall"]["n_days"],
                "Mean ΔMAE": round(_unc[_m]["vs_original_overall"]["mean_diff"], 3),
                "95% Block-Boot CI": f"[{_unc[_m]['vs_original_overall']['ci95'][0]:+.3f}, {_unc[_m]['vs_original_overall']['ci95'][1]:+.3f}]",
                "p-value": round(_unc[_m]["vs_original_overall"]["p_value"], 4),
            } for _m in ("Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined")
        ] + [
            {
                "Comparison": f"{_m} vs Original (Spike >=250)",
                "Days": _unc[_m]["vs_original_spike"]["n_days"],
                "Mean ΔMAE": round(_unc[_m]["vs_original_spike"]["mean_diff"], 3),
                "95% Block-Boot CI": f"[{_unc[_m]['vs_original_spike']['ci95'][0]:+.3f}, {_unc[_m]['vs_original_spike']['ci95'][1]:+.3f}]",
                "p-value": round(_unc[_m]["vs_original_spike"]["p_value"], 4),
            } for _m in ("Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined")
        ], selection=None),
    ])


@app.cell(hide_code=True)
def _(eda_show, mo, spike_aware_report):
    mo.stop(spike_aware_report is None)

    _rep = spike_aware_report["representative_spike_event"]
    _topf = spike_aware_report["top_features_exp1"][:15]
    _abl = spike_aware_report["ablation_exp1"]
    _onsets = spike_aware_report["onset_performance"]
    _audit = spike_aware_report["leakage_audit"]

    _rep_rows = []
    for _r in _rep["series_30m"]:
        for _lbl in ("actual", "AEMO", "Original XGBoost", "Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined"):
            if _lbl in _r:
                _rep_rows.append({"timestamp": _r["timestamp"], "series": "Actual" if _lbl == "actual" else _lbl, "price": _r[_lbl]})

    sa_rep_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Actual vs 30-minute predicted prices around the peak validation spike event.",
        "width": "container", "height": 250,
        "data": {"values": _rep_rows},
        "mark": {"type": "line", "strokeWidth": 2},
        "encoding": {
            "x": {"field": "timestamp", "type": "temporal", "title": f"Representative spike ({_rep['onset'][:10]}, peak {_rep['peak_price']:.1f} AUD/MWh)", "axis": {"format": "%H:%M"}},
            "y": {"field": "price", "type": "quantitative", "title": "30-min Price (AUD/MWh)"},
            "color": {
                "field": "series", "type": "nominal", "title": None, "legend": {"orient": "top"},
                "scale": {
                    "domain": ["Actual", "AEMO", "Original XGBoost", "Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined"],
                    "range": ["#111827", "#168170", "#3969c5", "#0284c7", "#d97706", "#8b4676"],
                },
            },
            "strokeDash": {
                "field": "series", "legend": None,
                "scale": {
                    "domain": ["Actual", "AEMO", "Original XGBoost", "Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined"],
                    "range": [[1, 0], [2, 2], [4, 2], [1, 0], [1, 0], [1, 0]],
                },
            },
        },
    }

    mo.vstack([
        mo.md("### 3. Representative spike event (30-minute horizon predictions)"),
        eda_show(sa_rep_spec),
        mo.md("### 4. Feature importance, ablation & fresh onset performance"),
        mo.ui.table([
            {"Feature": _f["feature"], "New Precursor": "Yes" if _f["is_new_precursor"] else "Feature Set C", "Mean Gain (%)": round(_f["gain_pct"], 2)}
            for _f in _topf
        ], selection=None, page_size=15),
        mo.ui.table([
            {"Removed Feature Group": _r["removed_group"], "Features": _r["removed_features"], "Overall MAE": round(_r["overall_mae"], 3), "Normal MAE": round(_r["normal_mae"], 2), "Spike MAE": round(_r["spike_mae"], 2)}
            for _r in _abl
        ], selection=None),
        mo.ui.table([
            {"Lead Before Fresh Onset": _k, "Onsets": _v["n_onsets"], **{ _m: round(_v["mae"][_m], 2) for _m in ("AEMO", "Original XGBoost", "Exp 1 · Precursor Features", "Exp 2 · Spike-Weighted", "Exp 3 · Combined") }}
            for _k, _v in _onsets.items()
        ], selection=None),
        mo.md("### 5. Leakage audit & recommendation"),
        mo.json(_audit),
    ])


@app.cell(hide_code=True)
def _(mo):
    import json as _json
    from aemo_dataset import DATASET_DB as _dataset_db

    _fe_path = _dataset_db.with_name("final_spike_aware_evaluation.json")
    final_eval_report = _json.loads(_fe_path.read_text()) if _fe_path.exists() else None
    mo.vstack([
        mo.md("## 15 · Final spike-aware model evaluation"),
        mo.md(
            f"Locked Experiment 3 (**59 features**, per-target weights **1 / 1.5 / 2**, 12 direct XGBoost regressors, 90-day history) "
            f"evaluated on **November 2026** (8,619 common windows) and **December 2026** (1,634 common windows).\n\n"
            f"> **Retrospective notice:** {final_eval_report['retrospective_disclosure']}"
            if final_eval_report is not None else
            "Run `uv run python aemo_final_eval.py` to generate the Task 15 final evaluation report."
        ),
    ])
    return (final_eval_report,)


@app.cell(hide_code=True)
def _(eda_show, final_eval_report, mo):
    mo.stop(final_eval_report is None)

    _order = ["Persistence", "AEMO", "Original XGBoost C", "Spike-Aware XGBoost", "Chronos-2 C"]
    _colors = ["#697484", "#168170", "#3969c5", "#d97706", "#8b4676"]
    _horizons = [5 * (_i + 1) for _i in range(12)]
    _nov = final_eval_report["november"]
    _dec = final_eval_report["december"]

    def _summary_rows(_sp):
        _reg = {_m: {_r["regime"]: _r["mae"][_m] for _r in _sp["regimes"]} for _m in _order}
        _vol = _sp["volatility"]["by_window_range"][-1]["mae"]
        return [
            {
                "Model": _m,
                "Overall MAE": round(_sp["scores"][_m]["overall_mae"], 3),
                "vs AEMO (%)": round(_sp["improvement_vs_aemo_pct"][_m]["overall_pct"], 2),
                "RMSE": round(_sp["detection"][_m]["rmse"], 2),
                "Normal": round(_reg[_m]["Normal (0–150)"], 2),
                "High (150–250)": round(_reg[_m]["High (150–250)"], 2),
                "Spike (>=250)": round(_reg[_m]["Spike (>= 250)"], 2) if _reg[_m]["Spike (>= 250)"] is not None else None,
                "Ext Vol": round(_vol[_m], 2),
                "FPR (%)": round(100 * _sp["detection"][_m]["false_positive_rate"], 2),
                "Fit (s)": round(_sp["runtime"][_m]["fit_seconds"], 2) if _sp["runtime"][_m]["fit_seconds"] is not None else None,
                "Inf (s)": round(_sp["runtime"][_m]["inference_seconds"], 4) if _sp["runtime"][_m]["inference_seconds"] is not None else None,
            } for _m in _order
        ]

    fe_horizon_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Cumulative 12-horizon MAE across November 2026 and Retrospective December 2026.",
        "data": {"values": [
            {"period": _sp["split_name"], "model": _m, "minutes": _h, "mae": _sp["scores"][_m]["mae_by_horizon"][_i]}
            for _sp in (_nov, _dec) for _m in _order for _i, _h in enumerate(_horizons)
        ]},
        "facet": {"field": "period", "type": "nominal", "title": None},
        "columns": 2,
        "spec": {
            "width": 285, "height": 210,
            "mark": {"type": "line", "point": True, "strokeWidth": 2},
            "encoding": {
                "x": {"field": "minutes", "type": "quantitative", "title": "Forecast horizon (min)", "scale": {"domain": [5, 60]}, "axis": {"values": [5, 15, 30, 45, 60]}},
                "y": {"field": "mae", "type": "quantitative", "title": "MAE (AUD/MWh)", "scale": {"zero": True}},
                "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
                "strokeDash": {"field": "model", "scale": {"domain": _order, "range": [[4, 2], [2, 2], [4, 2], [1, 0], [1, 0]]}, "legend": None},
            },
        },
    }

    fe_dec_daily_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "description": "Retrospective December 2026 daily MAE across all five models.",
        "width": "container", "height": 230,
        "data": {"values": [
            {"date": _d["date"], "model": _m, "mae": _d["mae"][_m]}
            for _d in _dec["daily"] for _m in _order
        ]},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
        "encoding": {
            "x": {"field": "date", "type": "nominal", "axis": {"labelAngle": 0}, "title": "Target date (AEST)"},
            "xOffset": {"field": "model", "sort": _order},
            "y": {"field": "mae", "type": "quantitative", "title": "Daily MAE (AUD/MWh)"},
            "color": {"field": "model", "type": "nominal", "title": None, "scale": {"domain": _order, "range": _colors}, "legend": {"orient": "top"}},
        },
    }

    mo.vstack([
        mo.md("### 1. November 2026 validation (8,619 common windows; 0 spikes >= 250)"),
        mo.ui.table(_summary_rows(_nov), selection=None),
        mo.md("### 2. December 2026 — Retrospective evaluation (1,634 common windows)"),
        mo.ui.table(_summary_rows(_dec), selection=None),
        eda_show(fe_horizon_spec),
        eda_show(fe_dec_daily_spec),
        mo.md("### 3. Day-clustered paired uncertainty (Spike-Aware XGBoost vs baselines)"),
        mo.ui.table([
            {
                "Period": _sp["split_name"],
                "Comparison": _k,
                "Days": _v["n_days"],
                "Mean ΔMAE": round(_v["mean_diff"], 3),
                "95% Block-Boot CI": f"[{_v['ci95'][0]:+.3f}, {_v['ci95'][1]:+.3f}]",
                "p-value": round(_v["p_value"], 4),
            } for _sp in (_nov, _dec) for _k, _v in _sp["uncertainty"].items()
        ], selection=None),
        mo.md("### 4. Remaining weaknesses and limitations\n" + "\n".join(f"- {_item}" for _item in final_eval_report["remaining_weaknesses_and_limitations"])),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 16 · Project conclusion

    ### Summary of methodology & coverage
    - **Objective & design:** Forecast Queensland (QLD1) wholesale electricity spot prices across the next 12 five-minute intervals (5–60 minutes ahead) and benchmark against AEMO's five-minute predispatch (P5MIN) forecasts using equally weighted MAE on identical forecast windows.
    - **Data & availability:** Five years of five-minute QLD1 spot prices, demand, supply/generation, and P5MIN forecasts (`Oct 2021 – Dec 2026`). Historical inputs strictly obey `ready = max(slot, LASTCHANGED + 300 s) <= origin` and exclude updates arriving more than 300 s after settlement.
    - **Model selection & incremental features (November 2026 validation, 8,619 common windows):** Moving from **Feature Set A** (price & time) → **Set B** (+ demand) → **Set C** (+ available/dispatchable generation, semi-scheduled solar & wind, net interchange) consistently improved the top two models: **Chronos-2 C** (`10.516 → 10.420 → 10.294 AUD/MWh`) and **XGBoost C** (`11.090 → 11.195 → 10.836 AUD/MWh`), both outperforming AEMO (`11.051`), ARIMAX C (`11.552`), Persistence (`12.215`), and TabPFN C (`14.424`).

    ### Independent test findings (1–6 December 2026, 1,634 common windows)
    *(Locked configurations selected on November validation; evaluated once without retraining or tuning on December.)*
    - **Chronos-2 C** achieved **12.59% lower overall MAE** than AEMO (**11.754** vs **13.447 AUD/MWh**), beating AEMO on 5 of 6 days using frozen weights and a 7-day rolling context (`178.1 s` CPU inference).
    - **Original XGBoost C** achieved **11.40% lower overall MAE** than AEMO (**11.914** vs **13.447 AUD/MWh**), beating AEMO on all 6 days with substantially lower compute (`1.84 s` 90-day refit, `0.0057 s` inference).
    - **Horizon dominance:** Both models outperformed AEMO at **11 of 12 forecast horizons (10–60 minutes)**, with gains widening to **+20.55%** (Chronos-2 C) and **+17.93%** (XGBoost C) at 60 minutes. AEMO led only at the **5-minute horizon** (`5.717` vs `8.611` / `8.731`), where 44.6% of the persistence gap stems from the 5-minute availability buffer and 55.4% from AEMO's live NEMDE bid-stack and SCADA visibility.

    ### Retrospective investigation: spike precursors & spike-aware forecasting
    *(Distinguished from the independent test above because December error analysis motivated Tasks 13–15.)*
    - **Precursor discovery (pre-December data only):** Across 2,111 fresh isolated `>= 250 AUD/MWh` spike onsets (`Oct 2021 – Oct 2026`), **dispatch utilisation** (`d = +1.17`), **supply headroom** (`d = −1.16`), **headroom ratio** (`d = −1.01`), **low wind** (`d = −0.97`), and **elevated current price** (`d = +0.95`) were the strongest FDR-significant early-warning signals 5–60 minutes before onset.
    - **Spike-aware XGBoost (59 features + per-target weights `1 / 1.5 / 2`):** On spike-rich historical validation (`Aug–Nov 2025`, 34,219 windows), combining precursor features with mild spike weighting significantly improved both overall MAE (`−0.245`, `p = 0.020`) and spike MAE (`−5.158`, `p < 0.0001`) over Original XGBoost C. However, in the **retrospective December evaluation**, it improved overall MAE slightly (`11.874` vs `11.914`, best High-price MAE `20.88`) but **failed to improve December `>= 250` spike prediction** (`78.14` vs `75.95` Original / `64.94` Chronos-2 C / `43.25` AEMO) due to sparse spikes in its Sep–Nov training window and missing bid-stack/interconnector drivers.

    ### Limitations & future work
    - **Short independent test duration:** Only 6 days (1–6 December 2026) with max price `298.78 AUD/MWh` and zero extreme NEM cap spikes (`>= 300 AUD/MWh`).
    - **Estimated historical availability & issue-time asymmetry:** The `LASTCHANGED + 300 s` buffer excluded the `origin` interval 100% of the time in December, while AEMO P5MIN runs were issued 37–156 s (median 44 s) after our nominal cutoff with live SCADA/dispatch inputs.
    - **Remaining spike weaknesses & high-value data additions:** Historical QLD1 aggregates identify tightening conditions (4×–8× lift) but cannot predict exact spike timing/magnitude alone. Future work should incorporate **generator bid/offer stacks (`BIDPEROFFER_D`)**, **neighbouring NSW1 prices and transmission/interconnector constraints (`DISPATCHCONSTRAINT`)**, and **AEMO P5MIN predispatch demand/renewable forecasts**.
    - **Prospective verification:** Any production promotion of spike-aware or externally augmented models requires **prospective evaluation on fresh future market data** (or a single confirmatory run on the untouched `Aug–Oct 2026` holdout).
    """)


if __name__ == "__main__":
    app.run()
