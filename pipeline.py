import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_engineering import CATEGORICAL, clean_datasets, load_data, xy

# ----------------------------------------------------------------------------
# Settings (change them here)
# ----------------------------------------------------------------------------
SEED = 42
BOOST = 1.01
LEARNING_RATE = 0.08
TREE_DEPTH = 8
MAX_TREES = 1500
SURGE_LIMIT = 6

TRAIN = "data/train_test.csv"
VAL = "data/validation.csv"
DEC = "data/december_chart_inputs.csv"

OUT = Path("artifacts")
OUT.mkdir(exist_ok=True)

LOSSES = {"mae": "MAE", "rmse": "RMSE"}


# ----------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------
def make_model(loss, iterations):
    """Create one CatBoost model. `loss` is 'mae' or 'rmse'."""
    return CatBoostRegressor(
        iterations=iterations,
        learning_rate=LEARNING_RATE,
        depth=TREE_DEPTH,
        l2_leaf_reg=3.0,
        loss_function=LOSSES[loss],
        random_seed=SEED,
        verbose=False,
        cat_features=CATEGORICAL,
    )


def metrics(actual, predicted):
    """Return four common scores for a set of predictions."""
    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1e-9))) * 100)
    r2 = 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2)
    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2),
        "R2": round(float(r2), 4),
    }


def prep_split(raw, train_mask):
    train_part, medians = clean_datasets(raw[train_mask], fit=True)
    eval_part, _ = clean_datasets(raw[~train_mask], fit=False, medians=medians)
    for part in (train_part, eval_part):
        part["rpm"] = part["posted_rate"] / part["distance"]
    return train_part, eval_part


def drop_surge(df):
    """Remove surge loads. Returns the feature table and the prices."""
    not_surge = ~(df["rpm"] > SURGE_LIMIT).values
    features = xy(df)[not_surge]
    prices = df["posted_rate"].values[not_surge]
    return features, prices


def load_iters():
    """Read the tree counts saved by the 'tune' step."""
    return json.loads((OUT / "best_iters.json").read_text())


# ----------------------------------------------------------------------------
# Step 1: tune (find how many trees to use)
# ----------------------------------------------------------------------------
def stage_tune(raw):
    dates = pd.to_datetime(raw["date"])
    is_train = (dates < pd.Timestamp("2025-07-01")).values
    is_check = ((dates >= pd.Timestamp("2025-07-01")) &
                (dates < pd.Timestamp("2025-09-01"))).values

    subset = raw[is_train | is_check].reset_index(drop=True)
    train_mask = is_train[is_train | is_check]
    train_part, check_part = prep_split(subset, train_mask)

    X_train, y_train = drop_surge(train_part)
    X_check, y_check = drop_surge(check_part)

    best_trees = {}
    for loss in LOSSES:
        model = make_model(loss, MAX_TREES)
        # stop if the Jul-Aug error has not improved for 150 trees
        model.set_params(early_stopping_rounds=150, eval_metric="MAE")
        model.fit(X_train, y_train, eval_set=(X_check, y_check), use_best_model=True)
        best_trees[loss] = int(model.get_best_iteration()) + 1
        print(f"tune {loss}: best number of trees = {best_trees[loss]}")

    (OUT / "best_iters.json").write_text(json.dumps(best_trees))


# ----------------------------------------------------------------------------
# Step 2: evaluate (honest score on Sep-Oct)
# ----------------------------------------------------------------------------
def stage_evaluate(raw):
    best_trees = load_iters()
    dates = pd.to_datetime(raw["date"])
    is_train = (dates < pd.Timestamp("2025-09-01")).values  # Jan-Aug trains, Sep-Oct tests

    train_part, test_part = prep_split(raw, is_train)
    X_train, y_train = drop_surge(train_part)
    X_test = xy(test_part)                       # note: surges stay in the test data
    y_test = test_part["posted_rate"].values

    predictions = {}
    for loss in LOSSES:
        model = make_model(loss, best_trees[loss])
        model.fit(X_train, y_train)
        predictions[loss] = model.predict(X_test)

    blend = 0.5 * predictions["mae"] + 0.5 * predictions["rmse"]
    final = blend * BOOST

    results = {
        "CatBoost MAE-loss": metrics(y_test, predictions["mae"]),
        "CatBoost RMSE-loss": metrics(y_test, predictions["rmse"]),
        "50/50 blend": metrics(y_test, blend),
        f"blend x {BOOST} (final)": metrics(y_test, final),
    }

    is_normal = ~(test_part["rpm"] > SURGE_LIMIT).values
    results["final, non-surge rows only"] = metrics(y_test[is_normal], final[is_normal])

    squared_error = (final - y_test) ** 2
    results["_n_train"] = int(len(X_train))
    results["_n_holdout"] = int(len(y_test))
    results["_surge_share_of_sq_err"] = round(
        float(squared_error[~is_normal].sum() / squared_error.sum()), 4)

    for name, value in results.items():
        print(f"{name:30s} {value}")
    (OUT / "final_model_eval.json").write_text(json.dumps(results, indent=2))


# ----------------------------------------------------------------------------
# Step 3: final (train on everything and predict)
# ----------------------------------------------------------------------------
def stage_final(raw):
    best_trees = load_iters()

    train, medians = clean_datasets(raw, fit=True)
    train["rpm"] = train["posted_rate"] / train["distance"]
    X_train, y_train = drop_surge(train)

    models = {}
    for loss in LOSSES:
        model = make_model(loss, int(best_trees[loss] * 1.1))
        model.fit(X_train, y_train)
        model.save_model(str(OUT / f"cat_{loss}.cbm"))
        models[loss] = model

    def predict(raw_rows):
        """Clean new rows the same way as training, then average both models."""
        cleaned, _ = clean_datasets(raw_rows, fit=False, medians=medians)
        features = xy(cleaned)
        average = 0.5 * models["mae"].predict(features) + 0.5 * models["rmse"].predict(features)
        return average * BOOST

    val_raw = load_data(VAL)
    val_predictions = predict(val_raw)
    pd.DataFrame({"load_id": val_raw["load_id"], "predicted_rate": val_predictions}).to_csv(
        "validation_predictions.csv", index=False)

    dec_raw = pd.read_csv(DEC)
    dec_inputs = dec_raw.drop(columns=["predicted_rate"], errors="ignore")
    dec_predictions = predict(dec_inputs)
    dec_output = dec_inputs.copy()
    dec_output["predicted_rate"] = dec_predictions
    dec_output.to_csv(DEC, index=False)

    assert (val_predictions > 0).all() and (dec_predictions > 0).all(), "found a non-positive prediction"
    print(pd.Series(val_predictions).describe().round(1).to_string())
    print("wrote validation_predictions.csv and", DEC)


# ----------------------------------------------------------------------------
# Run the chosen step(s)
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train, evaluate and predict.")
    parser.add_argument("--stage", default="all", choices=["all", "tune", "evaluate", "final"],
                        help="which step to run (default: all)")
    args = parser.parse_args()

    raw = load_data(TRAIN)
    if args.stage in ("all", "tune"):
        stage_tune(raw)
    if args.stage in ("all", "evaluate"):
        stage_evaluate(raw)
    if args.stage in ("all", "final"):
        stage_final(raw)


if __name__ == "__main__":
    main()