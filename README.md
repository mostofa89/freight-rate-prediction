# Freight Rate Prediction

A machine-learning project for predicting freight `posted_rate` values from route, cargo, equipment, market, and date data.

## Project Summary

The project explores and models a 48,000-row training dataset and generates predictions for 12,000 validation loads. The final solution uses an evenly weighted blend of two CatBoost regressors:

- MAE-loss CatBoost model
- RMSE-loss CatBoost model
- Final multiplier: `1.01`

## Data

| File | Rows | Purpose |
|---|---:|---|
| `data/train_test.csv` | 48,000 | Historical loads with `posted_rate` |
| `data/validation.csv` | 12,000 | Loads requiring `predicted_rate` |
| `data/december_chart_inputs.csv` | 31 | Fixed December route predictions |

Training observations range from January through October 2025. Validation data starts in November 2025.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt