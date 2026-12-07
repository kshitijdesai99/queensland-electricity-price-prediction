# Queensland Electricity Price Forecasting

**Objective:** Predict electricity prices for the next hour at five-minute intervals (12 predictions) and evaluate whether our models outperform AEMO's forecasts.

**Environment:** Python, Marimo notebooks.

**Project status:** All tasks (01–16) are complete.

## Project checklist

### Phase 1 — Data

- [x] **01. Data acquisition** — Download historical Queensland electricity prices, demand and AEMO forecasts.
- [x] **02. Data cleaning** — Handle missing values, duplicates, invalid observations and timestamp inconsistencies.
- [x] **03. Exploratory data analysis** — Visualise historical prices, demand and basic temporal patterns.
- [x] **04. Feature engineering** — Create lagged features, rolling statistics and time-based features, starting with feature set A below.
- [x] **05. Dataset preparation** — Build chronological X–Y splits with 12-step prediction targets.

### Phase 2 — Modelling

- [x] **06. Persistence baseline** — Repeat the latest eligible price and compare validation MAE with AEMO.
- [x] **07. Statistical model** — Evaluate the price-only ARIMA baseline on validation.
- [x] **08. Gradient boosting model** — Compare XGBoost training histories and evaluate the selected fit on November.
- [x] **09. Tabular foundation model** — Compare fixed TabPFN contexts and evaluate the selected context on November.
- [x] **10. Time-series foundation model** — Compare rolling Chronos contexts and evaluate the selected context on November.

### Phase 3 — Evaluation

- [x] **11. Model comparison** — Compare all models against AEMO using MAE, both overall and per forecast horizon.
- [x] **12. Error analysis** — Understand where the models perform well or poorly and identify potential improvements.
- [x] **13. Price spike precursor analysis** — Identify statistically significant early-warning signals 5–60 minutes before >= 250 AUD/MWh spike onsets and verify out-of-time persistence.
- [x] **14. Spike-aware electricity price forecasting** — Validate precursor features (Exp 1), per-target spike-weighted training (Exp 2), and combined model (Exp 3) on Aug–Nov 2025 while keeping Aug–Oct 2026 and Dec 2026 untouched.
- [x] **15. Final spike-aware model evaluation** — Evaluate locked Experiment 3 on November 2026 and retrospective December 2026 against Persistence, AEMO, Original XGBoost C, and Chronos-2 C.
- [x] **16. Conclusion** — Document findings, limitations and experimental results.

## Incremental feature engineering

| Feature set | Information included | Implementation status |
|---|---|---|
| **A** | Historical prices and time information | Complete |
| **B** | A + electricity demand | Complete on November validation |
| **C** | B + generation availability, cleared generation, semi-scheduled solar and wind, and net interchange | Complete on November validation |

Use November validation to compare feature sets. Keep the final test period out of feature selection.

## Experimental rules

- Prevent data leakage.
- Use the same six-day held-out test period for all models: 1–6 December 2026, through the latest available actual observations in the downloaded snapshot.
- Preserve genuine electricity price spikes.
- Keep feature engineering and hyperparameter tuning minimal initially.
- Introduce additional complexity only when justified by results.
