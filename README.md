# G19: next-day PM2.5 forecasting with a Transformer
Master 1 Data Science, 2026-2027. Zebiri Aya Nourhene. Supervisor: Ms. Bellatar.

At the end of day *t* we predict PM2.5 on day *t+1* at the same station, using only data dated up to *t*.

**Status:** milestones 1 and 2 are done: data preparation, nested cross-validation of four models, and the single final test (`results/BXX-YY/test_lock.json`). Report: `reports/Report_Milestones_1_2_G19.pdf`. Statistical tests and explainability (milestone 3): NOT RUN.

## Run
1. Put `pm25.csv`, `gee_features_daily.csv` and `combined_gee_pm25.csv` in `data/raw/` (not committed).
2. `make setup`, `make eda`, `make folds`, `make test`. Without `make`, run the commands written in the `Makefile`.
3. `make train` (cross-validation, about 7 hours on our CPU), `make robustness` (includes the final search), `make report`.
4. The final test is `make test-final`. It has already been run and a lock file refuses a second run.

Outputs: `results/BXX-YY/` (CSV files), `reports/figures/`, `reports/sections/`. `BXX-YY` is a placeholder for the binome ID.
Decisions: `docs/DECISIONS.md`.
