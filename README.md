# Queensland electricity price forecasting

Predict the next hour of wholesale spot prices in Queensland (QLD1) at five-minute resolution and compare the 12 predictions with AEMO’s five-minute predispatch forecasts.

## Progress

Tasks 01–05 are complete. The [Marimo notebook](notebook.py) covers acquisition, cleaning, exploratory analysis, Feature Set A, and chronological X–Y preparation. The model and benchmark results are pending. The [project checklist](checklist.md) and [column dictionary](column_dictionary.md) record the work and data definitions.

| Split | Target period (AEST) | Prepared X | Prepared Y |
|---|---|---:|---:|
| Training | October 2021 through 31 October 2026 | 520,287 × 10 | 520,287 × 12 |
| Validation | 1–30 November 2026 | 8,620 × 10 | 8,620 × 12 |
| Test | 1 December through 6 December 2026 at 17:00 | 1,634 × 10 | 1,634 × 12 |

The retained rows have zero missing values. All 12 targets for each row stay within its split. Nine validation predictions from 11:00 to 11:40 AEST on 1 November were skipped because the 24-hour price lag was unavailable.

Feature Set A uses historical prices and Queensland time. Historical price availability is estimated as five minutes after `LASTCHANGED`, with inputs restricted to intervals that have ended. Prices updated more than five minutes after their interval ended are excluded from inputs and retained as labels. In a 30-minute live check, all six new dispatch prices were downloaded about four minutes before their intervals ended. Those times measure successful retrieval and support keeping the historical timing assumption explicit.

## Run locally

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
uv sync
uv run python aemo_acquisition.py download
uv run python aemo_acquisition.py summarise
uv run python aemo_cleaning.py
uv run python aemo_dataset.py
uvx marimo@latest edit notebook.py
```

The acquisition downloads several gigabytes. Raw archives, generated SQLite databases, local availability captures, and Marimo session state are kept locally. The counts above describe the captured snapshot. Later downloads depend on the reports available from AEMO and can have a different cutoff. [AEMO historical archives](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/) · [Dispatch archives](https://nemweb.com.au/Reports/Archive/DispatchIS_Reports/) · [Forecast archives](https://nemweb.com.au/Reports/Archive/P5_Reports/)

Run the regression suite with `uv run python -m unittest discover -s tests -v`.
