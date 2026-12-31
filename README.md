# G19: next-day PM2.5 forecasting with a Transformer
Master 1 Data Science, 2026-2027. Zebiri Aya Nourhene. Supervisor: Ms. Bellatar.

At the end of day *t* we predict PM2.5 on day *t+1* at the same station, using only data dated up to *t*.

**Status:** milestones 1, 2 and 3 are done.

| RMSE (µg/m³) | Transformer | XGBoost | ElasticNet | Persistence |
|---|---|---|---|---|
| final test, run once | 5.24 | 5.37 | 5.37 | 5.88 |

- Final global report: `reports/Final_Report_G19.pdf`.
- One report per milestone: `reports/Report_Milestone_1_G19.pdf` (data), `reports/Report_Milestone_2_G19.pdf` (models), `reports/Report_Milestone_3_G19.pdf` (statistics and explainability).
- These four PDFs are the submitted versions, laid out by hand. `make report` writes its automatic versions to `reports/generated/` and never overwrites them.
- Optional parts included: 3 and 7 day forecasts (temporal validation only) and exact SHAP values.
- Slides with notes: `presentation/Slides_G19.pptx`.

## Run
1. Put `pm25.csv`, `gee_features_daily.csv` and `combined_gee_pm25.csv` in `data/raw/` (not committed).
2. `make setup`, `make eda`, `make folds`, `make test`. Without `make`, run the commands written in the `Makefile`.
3. `make train` (cross-validation, about 7 hours on our CPU), `make robustness` (includes the final search), `make explain`, `make stats`, `make report`, `make validate`.
4. The final test is `make test-final`. It has already been run and a lock file refuses a second run.

Outputs: `results/BXX-YY/` (CSV files), `reports/figures/`, `reports/sections/`. `BXX-YY` is a placeholder for the binome ID.
Decisions: `docs/DECISIONS.md`.
