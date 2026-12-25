# Trying PrismaDV on a fraud detection pipeline

I ran [PrismaDV](https://github.com/deem-data/PrismaDV), which generates data unit tests from the code that uses the data,
on a simplified script of the [fraud detection project](../README.md) in this repository.

## Setup
- Google Colab, model `gemini-3.1-flash-lite`
- A sample of 2,050 training rows, reduced to 4 columns (`Time`, `V1`, `Amount`, `Class`) to fit the free API limit
- One successful run, after earlier attempts stopped on model and quota errors

## What I observed
- **Sensible:** no missing values, numeric types for `V1` and `Amount`, non-negative `Amount`.
- **Wrong:** it asked for checks on `Time`, although the script drops `Time` before training.
- **Wrong:** one stated assumption says CatBoost cannot handle missing values. By default it can for numeric features.
- **Did not work:** the check that `Class` is 0 or 1, and the distinct-value check on `V1`, failed validation.
- **Questionable:** requiring some fraud in every batch would raise false alarms.

These results say little about PrismaDV in general: one simple script, 4 columns, a small model.

## Files
- `fraud_pipeline.py`: the code PrismaDV analysed
- `run_fraud.py`: how I called it
- `constraints.yaml`: its output
- `run_log.txt`: the log of the successful run

To repeat it, clone PrismaDV into a `PrismaDV` folder inside this one, create `sample.csv` from the
[Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) with the 4 columns above,
set `GEMINI_API_KEY`, and run `uv run --project PrismaDV python run_fraud.py gemini-3.1-flash-lite`.

## Sensible checks on later data
PrismaDV's sample came only from the first 60% of the data. I rewrote its sensible suggestions in `pandas`
(PrismaDV itself was not run again) and applied them to the later 113,923 rows. All checks passed in both periods.
These rows are from the same dataset and two days, so this is not a test on newly collected data.

Script: `check_later_data.py` (needs `data/creditcard.csv`). Output: `check_later_data_output.txt`.
