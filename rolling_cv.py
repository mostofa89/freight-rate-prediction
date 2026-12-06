import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_engineering import clean_datasets, load_data, xy
from pipeline import OUT, SURGE_LIMIT, TRAIN, load_iters, make_model

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FIRST_TRAIN_SIZE = 12000 
TEST_SIZE = 6000   
LAST_TRAIN_SIZE = 42000    
BOOSTS = [1.00, 1.01, 1.02, 1.03]  


def run_one_round(raw, train_size):
    """Train on the first `train_size` loads, test on the next TEST_SIZE loads."""
    train_raw = raw.iloc[:train_size]
    test_raw = raw.iloc[train_size:train_size + TEST_SIZE]

    train, medians = clean_datasets(train_raw, fit=True)
    test, _ = clean_datasets(test_raw, fit=False, medians=medians)

    rate_per_mile = train["posted_rate"] / train["distance"]
    not_surge = ~(rate_per_mile > SURGE_LIMIT).values
    X_train = xy(train)[not_surge]
    y_train = train["posted_rate"].values[not_surge]

    model = make_model("mae", load_iters()["mae"])
    model.fit(X_train, y_train)

    predictions = model.predict(xy(test))
    actual = test["posted_rate"].values

    result = {
        "train_rows": train_size,
        "test_from": test["date"].min(),
        "test_to": test["date"].max(),
    }
    for boost in BOOSTS:
        errors = predictions * boost - actual
        result[f"MAE_{boost}"] = round(float(np.abs(errors).mean()), 1)          
        result[f"RMSE_{boost}"] = round(float(np.sqrt((errors ** 2).mean())), 1) 
    return result


def summarize(rounds):
    """Average the errors over all rounds and count the rounds where 1.01 helped."""
    table = pd.DataFrame(rounds)
    summary = {}
    for column in table.columns:
        if column.startswith(("MAE_", "RMSE_")):
            summary[column] = round(float(table[column].mean()), 1)
    summary["folds_improved_MAE_at_1.01"] = int((table["MAE_1.01"] < table["MAE_1.0"]).sum())
    summary["folds_improved_RMSE_at_1.01"] = int((table["RMSE_1.01"] < table["RMSE_1.0"]).sum())
    return summary


def main():
    raw = load_data(TRAIN).sort_values("date", kind="stable").reset_index(drop=True)

    rounds = []
    for train_size in range(FIRST_TRAIN_SIZE, LAST_TRAIN_SIZE + 1, TEST_SIZE):
        result = run_one_round(raw, train_size)
        rounds.append(result)
        print(result, flush=True)

    summary = summarize(rounds)
    print("\nAverage over all rounds:")
    print(summary)

    (OUT / "rolling_cv.json").write_text(json.dumps({"folds": rounds, "mean": summary}, indent=2))


if __name__ == "__main__":
    main()