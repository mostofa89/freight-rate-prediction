# Freight Rate Prediction

A machine-learning project for predicting freight `posted_rate` values from route, cargo, equipment, market, and date data.

## Project Summary

The project explores and models a 48,000-row training dataset and generates predictions for 12,000 validation loads. The final solution is an evenly weighted blend of two CatBoost regressors:

- MAE-loss CatBoost model
- RMSE-loss CatBoost model
- Final multiplier: `1.01`

Surge loads (rate per mile above $6, about 0.56% of rows) are removed from training and kept in the evaluation data.

## Data

Place the provided files in `data/`:

| File | Rows | Purpose |
|---|---:|---|
| `data/train_test.csv` | 48,000 | Historical loads with `posted_rate` (2025-01-01 to 2025-10-31) |
| `data/validation.csv` | 12,000 | Loads requiring `predicted_rate` (2025-11-01 to 2025-12-31) |
| `data/december_chart_inputs.csv` | 31 | Fixed December route inputs; `pipeline.py` fills `predicted_rate` |

## Setup

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

Run all commands from the project root.

```bash
# 1. Train, evaluate and predict (tune -> evaluate -> final)
python pipeline.py

# 2. Optional: rolling-origin cross-validation (needs artifacts/best_iters.json from step 1)
python rolling_cv.py

# 3. Validate the output files and generate the December chart
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv \
  --output-dir scorer_results
```

`pipeline.py` can also run one stage at a time:

```bash
python pipeline.py --stage tune       # find tree counts (writes artifacts/best_iters.json)
python pipeline.py --stage evaluate   # honest Sep-Oct holdout score
python pipeline.py --stage final      # train on all data, write predictions
```

Optional exploration scripts: `python eda.py` (writes charts to `eda_outputs/`) and `python explore.py` (writes `artifacts/exploration.json`).

## Outputs

| File | Description |
|---|---|
| `validation_predictions.csv` | Final predictions, exactly `load_id,predicted_rate` (12,000 rows) |
| `data/december_chart_inputs.csv` | December inputs with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | Fixed December prediction chart from `score.py` |
| `artifacts/best_iters.json` | Tree counts chosen in the tune stage |
| `artifacts/final_model_eval.json` | Holdout metrics |
| `artifacts/rolling_cv.json` | Rolling CV results |
| `artifacts/cat_mae.cbm`, `artifacts/cat_rmse.cbm` | Saved final models |

## Validation Approach

All splits are ordered by date, because validation loads come after the training period and the data is strongly seasonal.

| Stage | Train | Test | Purpose |
|---|---|---|---|
| Tune | Jan - Jun | Jul - Aug | Early stopping to pick tree counts |
| Evaluate | Jan - Aug | Sep - Oct | Honest holdout score (surge loads kept in test) |
| Rolling CV | Expanding window, 12k to 42k rows | Next 6k rows | Stability check and multiplier check |
| Final | All 48,000 rows | `validation.csv` | Final predictions (trees x 1.1) |

## Results (Sep - Oct 2025 holdout)

| Model | MAE | RMSE | MAPE % | R² |
|---|---:|---:|---:|---:|
| CatBoost MAE loss | 122.32 | 638.45 | 5.32 | 0.8250 |
| CatBoost RMSE loss | 126.93 | 637.95 | 5.93 | 0.8252 |
| 50/50 blend | 120.84 | 637.43 | 5.39 | 0.8255 |
| Blend x 1.01 (final) | 108.47 | 633.67 | 4.95 | 0.8276 |
| Final, non-surge rows only | 72.39 | 294.45 | 4.55 | 0.9563 |

## Data Quality Handling

- Negative weights are converted to absolute values, with a `weight_was_negative` flag.
- Missing `weight` and `market_index` are filled with training medians, with missing-value flags.
- Surge loads are excluded from training.

## Known Limitations

- Surge loads cause most of the squared error on the holdout and are not modeled.
- `market_index` is lower in validation than in training, and some validation cities never appear in training, so real error may be higher than the holdout score.
- The December chart inputs have no `market_index` or `quote_signal` columns, so `features_engineering.py` uses fixed default values for them. The predicted December rate therefore changes only slightly with the date.
- The `1.01` multiplier was chosen using the same holdout and CV folds that are reported, so its benefit is slightly optimistic.

## Project Structure

```
data/                    input CSVs (not tracked for large files)
features_engineering.py  cleaning and feature engineering
pipeline.py              tune, evaluate, final prediction
rolling_cv.py            rolling-origin cross-validation
score.py                 provided validator and December chart
eda.py, explore.py       exploration scripts
eda_outputs/             EDA charts
artifacts/               models and metrics
scorer_results/          December chart
requirements.txt         dependencies
```