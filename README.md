# Queensland electricity price forecasting

I forecast Queensland’s wholesale electricity prices at five-minute intervals for the next hour. I compared each of the 12 predictions with the Australian Energy Market Operator (AEMO) forecast for the same interval.

Across 1,634 forecast windows from 1 to 6 December 2026, a pretrained time series model called Chronos-2 reduced mean absolute error (MAE) by **12.59%** compared with AEMO, from 13.447 to 11.754 Australian dollars per megawatt-hour. AEMO had the lowest error at five minutes. Chronos-2 had lower error than AEMO at every interval from 10 to 60 minutes ahead.

## Evaluation

The [notebook](notebook.py) follows the data from acquisition through model selection and price spike analysis. November results determined the model settings before the December test. See the [checklist](checklist.md) for completed experiments and the [column dictionary](column_dictionary.md) for field definitions.

| Split | Target period (AEST) | Prepared X | Prepared Y |
|---|---|---:|---:|
| Training | October 2021 through 31 October 2026 | 520,287 × 10 | 520,287 × 12 |
| Validation | 1–30 November 2026 | 8,620 × 10 | 8,620 × 12 |
| Test | 1 December through 6 December 2026 at 17:00 | 1,634 × 10 | 1,634 × 12 |

The retained rows have zero missing values. All 12 targets for each row stay within its split. Nine validation predictions from 11:00 to 11:40 AEST on 1 November were skipped because the 24-hour price lag was unavailable.

ARIMA(1,1,1) fitted on 90 days had the lowest November validation MAE across the nine ARIMA trials and issued forecasts for all 8,629 windows. XGBoost also selected a 90-day history and forecast 8,620 windows. On 8,619 common validation windows, overall MAE was 11.090 AUD/MWh for XGBoost, 11.785 for ARIMA, 12.215 for persistence and 11.051 for AEMO. The notebook shows the scores and XGBoost feature importance at all 12 horizons, along with trial timings and coverage.

TabPFN selected a fixed context of 10,000 recent training windows and forecast 8,620 November windows using median predictions and frozen pretrained weights. Its overall MAE on the same 8,619 common windows was 12.660 AUD/MWh. The notebook includes timing and memory measurements for all three context sizes.

Chronos-Bolt Small selected a rolling seven-day context and forecast all 8,629 November windows. Its overall MAE on the 8,619 common windows was 11.551 AUD/MWh. The notebook shows the six-model comparison at all 12 horizons.

Feature Set B adds six demand inputs and keeps the 10 original features. It has 513,299 training rows and 8,620 validation rows, with no missing values in the retained features or targets. Demand availability removes 6,988 otherwise usable training rows. The original price features and targets match Feature Set A exactly on the retained rows.

On the same 8,619 November windows, demand lowered MAE by 1.91% for ARIMAX and 0.92% for Chronos-2. It raised MAE by 0.95% for XGBoost and 1.37% for TabPFN. Chronos-2 with demand scored 10.420 AUD/MWh, compared with 11.051 for AEMO. The price-only Chronos-2 control scored 10.516, and the previous price-only Chronos-Bolt checkpoint scored 11.551. Marimo contains coverage, timings, all horizon scores, and XGBoost gain shares.

Feature Set C adds 15 supply inputs and retains all 513,299 Feature Set B training rows and 8,620 validation rows. Each retained row has 31 features and 12 targets with no missing values. On the same 8,619 November windows, supply reduced MAE by 0.07% for ARIMAX, 3.21% for XGBoost and 1.20% for Chronos-2 compared with Feature Set B. TabPFN MAE rose 12.40%. Chronos-2 with supply scored 10.294 AUD/MWh, and XGBoost with supply scored 10.836.

On the held-out December test period (1 December 00:00 through 6 December 17:00 AEST; 1,634 common 12-step windows, 100% coverage for all four forecasts), the locked Feature Set C configurations outperformed AEMO without retraining during testing. Chronos-2 C (frozen `amazon/chronos-2` weights, 7-day rolling context) achieved **11.754 AUD/MWh** (**+12.59%** vs AEMO) and XGBoost C (refit on 25,579 eligible 90-day windows through 30 November, excluding 1 window whose 60-minute target was not available by `2026-11-30 23:55:00+10:00`) achieved **11.914 AUD/MWh** (**+11.40%** vs AEMO), compared with **13.447 AUD/MWh** for AEMO and **14.548 AUD/MWh** (**-8.19%**) for persistence. AEMO P5MIN runs were issued 37–156 seconds (median 44 s) after our models' nominal cutoffs.

Feature Set A uses historical prices and Queensland time. Historical price availability is estimated as five minutes after `LASTCHANGED`, with inputs restricted to intervals that have ended. Prices updated more than five minutes after their interval ended are excluded from inputs and retained as labels. In a 30-minute live check, all six new dispatch prices were downloaded about four minutes before their intervals ended. Those times measure successful retrieval and support keeping the historical timing assumption explicit.

Demand uses the same availability rule. The lag offsets are relative to the latest eligible demand slot and the 60-minute mean requires 12 consecutive eligible slots. The historical audit excluded 2,688 demand rows updated more than five minutes after settlement. The archived retrieval timing is unknown outside the live probe.

## Repository map

The codebase follows the causal progression of the experiment from raw data ingestion through final spike-aware evaluation. All interactive tables and visualisations live in [notebook.py](notebook.py).

| Phase | Modules | Responsibility |
|---|---|---|
| **1 · Data & Features (01–05)** | `aemo_acquisition.py`, `aemo_cleaning.py`, `aemo_features.py`, `aemo_dataset.py`, `aemo_demand.py`, `aemo_supply.py` | Download raw AEMO archives, validate/clean physical dispatch runs, enforce `LASTCHANGED + 300 s` availability rules, and build chronological Feature Sets A, B, and C. |
| **2 · Validation Models (06–10)** | `aemo_evaluation.py`, `aemo_baseline.py`, `aemo_arima.py`, `aemo_arimax.py`, `aemo_arimax_supply.py`, `aemo_xgboost.py`, `aemo_tabpfn.py`, `aemo_chronos.py`, `aemo_chronos_demand.py`, `aemo_chronos_supply.py`, `aemo_feature_b.py`, `aemo_feature_b_tabular.py`, `aemo_feature_c.py` | Shared alignment/MAE scoring and November 2026 validation across Persistence, ARIMA/ARIMAX, XGBoost, TabPFN, and Chronos (Feature Sets A, B, and C). |
| **3 · Test, Diagnostics & Spike-Aware (11–15)** | `aemo_test_evaluation.py`, `aemo_error_analysis.py`, `aemo_spike_precursors.py`, `aemo_spike_aware.py`, `aemo_final_eval.py` | Held-out December test evaluation (Task 11), error analysis (Task 12), pre-December spike precursor discovery (Task 13), Aug–Nov 2025 spike-aware validation (Task 14), and final cumulative comparison (Task 15). |
| **Notebook, Docs & Tests** | `notebook.py`, `checklist.md`, `column_dictionary.md`, `tests/test_aemo_*.py` | End-to-end Marimo report (50 cells), project checklist, data dictionary, and 56 automated unit tests. |

## Conclusion

### Independent test results (1–6 December 2026; 1,634 common windows)

Using locked Feature Set C configurations selected strictly on November validation (without retraining or tuning on December):

- **Chronos-2 C** achieved **12.59% lower overall MAE** than AEMO (**11.754** vs **13.447 AUD/MWh**) using frozen weights and a 7-day rolling context (`178.1 s` CPU inference).
- **Original XGBoost C** achieved **11.40% lower overall MAE** than AEMO (**11.914** vs **13.447 AUD/MWh**) with substantially lower compute (`1.84 s` 90-day refit, `0.0057 s` inference), beating AEMO on all 6 days.
- **Both models outperformed AEMO at 11 of 12 forecast horizons (10–60 minutes)**, while AEMO led at the **5-minute horizon** (`5.717` vs `8.611` / `8.731`). Diagnostic decomposition showed 44.6% of the 5-minute persistence gap comes from our conservative `LASTCHANGED + 300 s` availability buffer and 55.4% from AEMO's live NEMDE bid-stack and SCADA visibility.

### Retrospective spike investigation (Tasks 13–15)

Motivated by December error analysis (and therefore **retrospective** for December, though developed strictly on pre-December data):

- **Spike precursor analysis** across 2,111 fresh `>= 250 AUD/MWh` onsets (`Oct 2021–Oct 2026`) confirmed **dispatch utilisation**, **supply headroom**, **headroom ratio**, **low wind**, and **elevated current price** as the strongest early-warning signals 5–60 minutes before onset.
- **Spike-aware XGBoost** (59 features + per-target weights `1 / 1.5 / 2`) significantly improved both overall MAE (`−0.245`, `p = 0.020`) and spike MAE (`−5.158`, `p < 0.0001`) on spike-rich historical validation (`Aug–Nov 2025`, 34,219 windows), and improved November high-price and extreme-volatility MAE. However, in the retrospective December evaluation, it improved overall MAE slightly (`11.874` vs `11.914`) but **failed to improve December `>= 250` spike prediction** (`78.14` vs `75.95` Original / `64.94` Chronos-2 C / `43.25` AEMO).

### Limitations & future work

- **Short independent test window:** Six days (`1–6 Dec 2026`, max `298.78 AUD/MWh`, zero `>= 300` cap spikes).
- **Estimated historical availability & issue-time asymmetry:** The 300 s `LASTCHANGED` buffer masks the `origin` interval 100% of the time in December, while AEMO issues P5MIN 37–156 s (median 44 s) after our nominal cutoff.
- **Missing physical/market drivers for spikes:** Incorporating **generator bid/offer stacks (`BIDPEROFFER_D`)**, **neighbouring NSW1 prices and transmission constraints (`DISPATCHCONSTRAINT`)**, and **P5MIN predispatch demand/renewable forecasts** is the clearest path to closing the remaining spike gap.
- **Prospective verification:** Future model promotions should be verified prospectively on fresh market data (or via a single confirmatory run on the untouched `Aug–Oct 2026` holdout).

## Run locally

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). On macOS, install XGBoost's OpenMP runtime with `brew install libomp`. Run these commands from the repository root. [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.4.0/install.html)

```sh
uv sync
uv run python aemo_acquisition.py download
uv run python aemo_acquisition.py summarise
uv run python aemo_cleaning.py
uv run python aemo_dataset.py
uv run python aemo_baseline.py
uv run python aemo_arima.py
uv run python aemo_xgboost.py
uv run python aemo_tabpfn.py
uv run python aemo_chronos.py
uv run python aemo_feature_b.py
uv run python aemo_feature_c.py
uv run python aemo_test_evaluation.py
uv run python aemo_error_analysis.py
uv run python aemo_spike_precursors.py
uv run python aemo_spike_aware.py
uv run python aemo_final_eval.py
uvx marimo@latest edit notebook.py
```

The TabPFN command runs 12 independent regressions per context on a supported accelerator. It downloads Prior Labs' TabPFN v2 regression checkpoint on first use and writes a local validation report to `data/prepared/tabpfn_validation.json`. Marimo loads this report without repeating inference. [TabPFN v2 model card](https://huggingface.co/Prior-Labs/TabPFN-v2-reg)

The Chronos command downloads the pinned Chronos-Bolt Small checkpoint on first use and writes `data/prepared/chronos_validation.json`. It reads the Task 09 comparison after verifying the matched November windows against the current data. [Chronos-Bolt Small model card](https://huggingface.co/amazon/chronos-bolt-small)

The Feature Set B command writes a separate train and validation database and a November comparison report. It runs XGBoost and TabPFN in different processes so their OpenMP runtimes stay isolated. TabPFN requires an accelerator for the 10,000-row context. Chronos-2 uses the same frozen checkpoint and seven-day context for its price-only and demand runs. Demand enters as a past covariate. ARIMAX uses the most recent demand eligible one hour before each target. [Chronos-2 model card](https://huggingface.co/amazon/chronos-2)

The Feature Set C command reads five supply series from the local historical `DISPATCHREGIONSUM` archives and writes separate supply and prepared databases. It preserves Feature Sets A and B, reuses their November forecasts, and scores all three sets on the same windows. Use `--reuse` to reload Feature Set C results from the current data snapshot. December is excluded from the supply build and model evaluation. The recorded C runs for TabPFN and Chronos-2 overlapped on the Apple GPU, which affects the elapsed times. [AEMO electricity data model](https://tech-specs.docs.public.aemo.com.au/Content/TSP_EMMSDM57_May2026/Electricity_Data_Model.htm)

The acquisition downloads several gigabytes. Raw archives, generated SQLite databases, local availability captures, and Marimo session state are kept locally. The counts above describe the captured snapshot. Later downloads depend on the reports available from AEMO and can have a different cutoff. [AEMO historical archives](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/) · [Dispatch archives](https://nemweb.com.au/Reports/Archive/DispatchIS_Reports/) · [Forecast archives](https://nemweb.com.au/Reports/Archive/P5_Reports/)

Run the regression suite with `uv run python -m unittest discover -s tests -v`.

## Reusing the pipeline

`historical_price_availability(prices)` applies the agreed settlement and update rules. `iter_price_features(prices)` yields Feature Set A as of each cutoff, with the timestamp of the latest eligible price. Later feature sets can add inputs at those same cutoffs after checking their availability.

`prepare_dataset(prices, feature_rows, feature_columns, destination)` takes chronological `(cutoff, values)` rows with cutoffs in epoch seconds. The ordered column mapping uses `INTEGER` or `REAL` for finite numeric inputs. An absent key or `None` marks an unavailable feature. The function derives X’s width from the supplied columns, looks up Y from the original prices, and keeps all 12 targets inside one split. `build_dataset()` remains the entry point for Feature Set A.

The modelling stages share forecast alignment and scoring. Each fitted model will supply the same input and forecast interfaces.

| Function | Responsibility |
|---|---|
| `fit_<model>(x_train, y_train, **settings)` | Fit one model using the training rows and the ordered features supplied by its dataset. Keep any model-specific transformations with the fitted model. |
| `predict_<model>(fitted_model, x)` | Return the 12 horizons for each input row in its original order. Keep the prediction and target timestamps alongside the values. |
| `predict_persistence(inputs)` | Repeat the latest eligible price in each input row for all 12 horizons. |
| `align_forecasts(model_forecasts, benchmark_rows, actuals)` | Match runs by their first target and every target interval. Retain the recorded AEMO issue time and report unmatched windows. |
| `score_mae(predictions, actuals)` | Report overall and per-horizon MAE using matching forecast and actual windows. |
