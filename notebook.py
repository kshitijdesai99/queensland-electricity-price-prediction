import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def data_acquisition():
    import marimo as mo

    mo.md("""
    # Queensland electricity price forecasting

    ## 01 · Data acquisition

    Raw five-minute data for **QLD1**. The notebook streams Queensland rows from the
    original AEMO ZIPs. All timestamps are in NEM market time (AEST, UTC+10).

    | Experiment phase | Dates |
    | --- | --- |
    | Training | All available five-minute spot-price history through 31 October 2026 |
    | Validation | 1–30 November 2026 |
    | Final training | Combine training and validation after model selection |
    | Test | 1–6 December 2026, through the latest available actuals |

    Produce 12 five-minute predictions per forecast and score with MAE. Retrain
    every six days after the initial evaluation.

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


if __name__ == "__main__":
    app.run()
