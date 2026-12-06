# Queensland Electricity Price Forecasting

**Objective:** Predict electricity prices for the next hour at five-minute intervals (12 predictions) and evaluate whether our models outperform AEMO's forecasts.

**Environment:** Python, Marimo notebooks.

**Project status:** Tasks 01–05 are complete. Tasks 06–13 are pending.

## Project checklist

### Phase 1 — Data

- [x] **01. Data acquisition** — Download historical Queensland electricity prices, demand and AEMO forecasts.
- [x] **02. Data cleaning** — Handle missing values, duplicates, invalid observations and timestamp inconsistencies.
- [x] **03. Exploratory data analysis** — Visualise historical prices, demand and basic temporal patterns.
- [x] **04. Feature engineering** — Create lagged features, rolling statistics and time-based features, starting with feature set A below.
- [x] **05. Dataset preparation** — Build chronological X–Y splits with 12-step prediction targets.

### Phase 2 — Modelling

- [ ] **06. Persistence baseline** — Repeat the last observed price.
- [ ] **07. Statistical model** — ARIMA or ARIMAX.
- [ ] **08. Gradient boosting model** — XGBoost.
- [ ] **09. Tabular foundation model** — TabPFN.
- [ ] **10. Time-series foundation model** — Chronos.

### Phase 3 — Evaluation

- [ ] **11. Model comparison** — Compare all models against AEMO using MAE, both overall and per forecast horizon.
- [ ] **12. Error analysis** — Understand where the models perform well or poorly and identify potential improvements.
- [ ] **13. Conclusion** — Document findings, limitations and experimental results.

## Incremental feature engineering

| Feature set | Information included | Implementation status |
|---|---|---|
| **A** | Historical prices and time information | Complete |
| **B** | A + electricity demand | Deferred; consider using validation results after baseline performance is established |
| **C** | B + generation, solar, wind and interconnector flows | Deferred; consider using validation results after baseline performance is established |

Initially implement **only feature set A**. Establish baseline performance before deciding whether to introduce B and C. Use validation results to make those decisions; keep the final test period out of feature selection.

## Experimental rules

- Prevent data leakage.
- Use the same six-day held-out test period for all models: 1–6 December 2026, through the latest available actual observations in the downloaded snapshot.
- Preserve genuine electricity price spikes.
- Keep feature engineering and hyperparameter tuning minimal initially.
- Introduce additional complexity only when justified by results.
