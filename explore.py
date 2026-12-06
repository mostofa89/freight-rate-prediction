import json
import sys
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_engineering import CATEGORICAL, clean_datasets, load_data, xy
from pipeline import OUT, SURGE_LIMIT, TRAIN, VAL, drop_surge, metrics, prep_split

SEED = 42


# ----------------------------------------------------------------------------
# 1. Data-quality counts
# ----------------------------------------------------------------------------
def count_data_quality(train, validation):
    """Count the problems in the raw data and return the numbers as a dictionary."""
    rate_per_mile = train["posted_rate"] / train["distance"]

    train_cities = set(train["pickup"]) | set(train["delivery"])
    validation_cities = set(validation["pickup"]) | set(validation["delivery"])

    data_quality = {
        "train_rows": len(train),
        "val_rows": len(validation),
        "dup_load_ids": int(train["load_id"].duplicated().sum()),
        "neg_weight_train": int((train["weight"] < 0).sum()),
        "neg_weight_val": int((validation["weight"] < 0).sum()),
        "min_weight": float(train["weight"].min()),
        "missing_weight_train": int(train["weight"].isna().sum()),
        "missing_weight_val": int(validation["weight"].isna().sum()),
        "missing_mi_train": int(train["market_index"].isna().sum()),   # mi = market index
        "missing_mi_val": int(validation["market_index"].isna().sum()),
        "val_only_cities": sorted(validation_cities - train_cities),
    }
    rate_stats = {
        "min": float(train["posted_rate"].min()),
        "max": float(train["posted_rate"].max()),
        "mean": round(float(train["posted_rate"].mean()), 0),
        "median": float(train["posted_rate"].median()),
        "rpm_median": round(float(rate_per_mile.median()), 2),    # rpm = rate per mile
        "corr_distance": round(float(train["posted_rate"].corr(train["distance"])), 3),
    }
    surge_rows = int((rate_per_mile > SURGE_LIMIT).sum())
    return data_quality, rate_stats, surge_rows


# ----------------------------------------------------------------------------
# 2. Can surge loads be predicted?
# ----------------------------------------------------------------------------
def check_surge_predictability(train):
    """Try to tell surge loads from normal loads. AUC near 0.5 means "cannot"."""
    cleaned, _ = clean_datasets(train, fit=True)
    is_surge = ((cleaned["posted_rate"] / cleaned["distance"]) > SURGE_LIMIT).astype(int).values

    features = xy(cleaned).copy()
    for column in CATEGORICAL:                       # LightGBM wants "category" type for text columns
        features[column] = features[column].astype("category")

    model = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                           verbose=-1, random_state=SEED)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Each row gets a surge probability from a model that did NOT see that row.
    probabilities = cross_val_predict(model, features, is_surge, cv=folds, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(is_surge, probabilities)), 3)


# ----------------------------------------------------------------------------
# 3. Compare model types on the Sep-Oct hold-out
# ----------------------------------------------------------------------------
def one_hot(train_features, test_features):
    """Turn text columns into 0/1 columns. Needed by Ridge, Random Forest, etc."""
    both = pd.concat([train_features, test_features])
    both = pd.get_dummies(both, columns=CATEGORICAL, dtype=float)
    return both.iloc[:len(train_features)], both.iloc[len(train_features):]


def make_categories_match(train_features, test_features):
    """For LightGBM: make train and test use the same list of city/equipment values."""
    train_out, test_out = train_features.copy(), test_features.copy()
    for column in CATEGORICAL:
        all_values = pd.api.types.union_categoricals(
            [train_features[column].astype("category"), test_features[column].astype("category")]
        ).categories
        train_out[column] = pd.Categorical(train_features[column], categories=all_values)
        test_out[column] = pd.Categorical(test_features[column], categories=all_values)
    return train_out, test_out


def compare_models(raw):
    """Train several model types on Jan-Aug and score each on Sep-Oct."""
    dates = pd.to_datetime(raw["date"])
    is_train = (dates < pd.Timestamp("2025-09-01")).values

    train_part, test_part = prep_split(raw, is_train)
    X_train, y_train = drop_surge(train_part)          # surges removed from training only
    X_test = xy(test_part)
    y_test = test_part["posted_rate"].values

    X_train_num, X_test_num = one_hot(X_train, X_test)  # number-only version of the data

    results = {}

    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    results["Ridge"] = metrics(y_test, model.fit(X_train_num, y_train).predict(X_test_num))

    model = RandomForestRegressor(150, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    results["Random Forest"] = metrics(y_test, model.fit(X_train_num, y_train).predict(X_test_num))

    model = ExtraTreesRegressor(200, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    results["Extra Trees"] = metrics(y_test, model.fit(X_train_num, y_train).predict(X_test_num))

    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=SEED)
    results["HistGradientBoosting"] = metrics(y_test, model.fit(X_train_num, y_train).predict(X_test_num))

    X_train_cat, X_test_cat = make_categories_match(X_train, X_test)
    model = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                          verbose=-1, random_state=SEED)
    results["LightGBM"] = metrics(y_test, model.fit(X_train_cat, y_train).predict(X_test_cat))

    # Add our CatBoost score from pipeline.py so everything is in one table.
    eval_file = OUT / "final_model_eval.json"
    if eval_file.exists():
        results["CatBoost MAE-loss"] = json.loads(eval_file.read_text())["CatBoost MAE-loss"]

    for name, scores in results.items():
        print(name, scores, flush=True)
    return results


# ----------------------------------------------------------------------------
# 4. Which features does the final model use most?
# ----------------------------------------------------------------------------
def get_feature_importance():
    model_file = OUT / "cat_mae.cbm"
    if not model_file.exists():
        return None   # run pipeline.py first
    model = CatBoostRegressor().load_model(str(model_file))
    importance = pd.Series(model.get_feature_importance(), index=model.feature_names_)
    top8 = importance.sort_values(ascending=False).head(8)
    return {name: round(float(value), 1) for name, value in top8.items()}


# ----------------------------------------------------------------------------
# Run everything and save the numbers
# ----------------------------------------------------------------------------
def main():
    train = load_data(TRAIN)
    validation = load_data(VAL)

    results = {}
    data_quality, rate_stats, surge_rows = count_data_quality(train, validation)
    results["dq"] = data_quality
    results["rate_stats"] = rate_stats
    results["surge_rows"] = surge_rows
    results["surge_auc_5fold"] = check_surge_predictability(train)
    results["model_comparison_holdout"] = compare_models(train)

    importance = get_feature_importance()
    if importance is not None:
        results["feature_importance_top8"] = importance

    (OUT / "exploration.json").write_text(json.dumps(results, indent=2))

    # Print everything except the model table (it was printed above).
    summary = {key: value for key, value in results.items() if key != "model_comparison_holdout"}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
