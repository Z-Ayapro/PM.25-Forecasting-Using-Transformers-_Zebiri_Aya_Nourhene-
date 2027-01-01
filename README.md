# Next-day PM2.5 forecasting with a Transformer

Zebiri Aya Nourhene  
Master 1 Data Science, 2026-2027  
Supervisor: Ms. Bellatar

## About the project

In this project we want to predict the PM2.5 of tomorrow. At the end of each day, we use the data of a station up to that day, and we predict its PM2.5 for the next day. The technique assigned to us is the Transformer. To know if it is really useful, we compare it with three simpler models: persistence (tomorrow = today), ElasticNet and XGBoost.

## What we found

On the final test, the Transformer has the lowest RMSE (5.24 µg/m³). XGBoost and ElasticNet both have 5.37, and persistence has 5.88. So the Transformer is better than persistence, but its gain over the two other models is small, and it is not significant against ElasticNet. We also saw that the past values of PM2.5 give almost all the useful information, and that all our trained models have difficulty with very polluted days.

## What is in the repository

The reports are in the reports folder. There is one report for each milestone: Report_Milestone_1_G19.pdf explains the data, Report_Milestone_2_G19.pdf the models, and Report_Milestone_3_G19.pdf the statistical tests and the explanations. Final_Report_G19.pdf brings everything together, so it is the best one to start with. The slides are in presentation/Presentation.pptx.

The notebook PM25_Transformer_G19.ipynb runs the whole project and shows the results step by step.

The results are CSV files in results/BXX-YY, and the figures are in the figures folder.

## How to run it

First, put the three data files (pm25.csv, gee_features_daily.csv and combined_gee_pm25.csv) in the data/raw folder. They are not in the repository.

The easiest way is the notebook: run make setup, open PM25_Transformer_G19.ipynb with the Python of .venv as the kernel, and choose Run All. It takes about 5 minutes, because it uses the trainings that are already saved. It works in a separate folder (notebook_run), so it does not change our results. To repeat all the trainings too, set FROM_ZERO = True in the notebook.

You can also run these commands in this order: make setup, make eda, make folds, make test, make train, make robustness, make explain, make extras, make stats, make report and make validate. If you do not have make, you can copy the commands from the Makefile. Be patient with make train: it took about 7 hours on our CPU.

The final test has its own command, make test-final. We already ran it once, and a lock file refuses a second run. We did this on purpose, so that we could not try again to get a better score.

The command make report writes automatic versions of the reports in reports/generated. It does not change the four PDFs that we submit, because their layout was made separately.

## Limits

We only had a CPU, so we did 15 trials instead of the 50 that we planned. We also tested forecasts at 3 and 7 days, but only in temporal validation, not on the final test. Some very high PM2.5 values are probably sensor errors. We kept them because we could not prove it.
