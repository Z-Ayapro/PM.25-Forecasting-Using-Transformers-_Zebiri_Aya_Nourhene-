# G19: next-day PM2.5 forecasting with a Transformer
Master 1 Data Science, 2026-2027. Zebiri Aya Nourhene, Ziane Lydia. Supervisor: Ms. Bellatar.

At the end of day *t* we predict PM2.5 on day *t+1* at the same station, using only data dated up to *t*.

**Status:** phases 1 (audit, cleaning, EDA) and 2 (samples, features, folds, leakage tests) are done. Models and results: NOT RUN.

## Run
1. Put `pm25.csv`, `gee_features_daily.csv` and `combined_gee_pm25.csv` in `data/raw/` (not committed).
2. `make setup`, `make eda`, `make folds`, `make test`. Without `make`, run the commands written in the `Makefile`.

Outputs: `results/BXX-YY/` (CSV files), `reports/figures/`, `reports/sections/`. `BXX-YY` is a placeholder for the binome ID.
Decisions: `docs/DECISIONS.md`.
