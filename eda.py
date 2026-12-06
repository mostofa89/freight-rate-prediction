"""Exploratory data analysis (EDA) for the freight-rate assessment.

How to run (from the repository root):
    python eda.py

What it does:
    - prints the main findings to the screen
    - saves the charts to the folder  eda_outputs/

Data used:
    data/train_test.csv   (labelled loads, Jan-Oct 2025)
    data/validation.csv   (loads we must predict, Nov-Dec 2025)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

TRAIN_FILE = "data/train_test.csv"
VALIDATION_FILE = "data/validation.csv"
OUTPUT_DIR = Path("eda_outputs")
SURGE_LIMIT = 6  # a load paying more than $6 per mile is called a "surge"


# ----------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------
def print_title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def save_chart(filename):
    """Save the chart we just drew into eda_outputs/ and close it."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"(chart saved: {path})")


# ----------------------------------------------------------------------------
# Step 0: load the data
# ----------------------------------------------------------------------------
def load_data():
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    # Turn the date text into real dates so we can group by month.
    train["date"] = pd.to_datetime(train["date"])
    validation["date"] = pd.to_datetime(validation["date"])
    train["month"] = train["date"].dt.month
    validation["month"] = validation["date"].dt.month

    # rate per mile (rpm) = price divided by distance. It is easier to compare
    # loads of different lengths with this number than with the raw price.
    train["rpm"] = train["posted_rate"] / train["distance"]
    return train, validation


# ----------------------------------------------------------------------------
# Step 1: overview
# ----------------------------------------------------------------------------
def overview(train, validation):
    print_title("1. Overview")
    print("Training rows:", len(train), "| Validation rows:", len(validation))
    print("Training dates:  ", train["date"].min().date(), "to", train["date"].max().date())
    print("Validation dates:", validation["date"].min().date(), "to", validation["date"].max().date())
    print("\nFirst 3 rows:")
    print(train.head(3).to_string())
    print("\nSummary statistics:")
    print(train[["distance", "weight", "market_index", "quote_signal", "posted_rate"]].describe().round(2))


# ----------------------------------------------------------------------------
# Step 2: data quality
# ----------------------------------------------------------------------------
def check_data_quality(train, validation):
    print_title("2. Data quality")

    # Missing values
    print("Missing values (train):")
    print(train[["weight", "market_index"]].isna().sum().to_string())
    print("Missing values (validation):")
    print(validation[["weight", "market_index"]].isna().sum().to_string())

    # Duplicates and impossible values
    print("\nDuplicate load_id values:", train["load_id"].duplicated().sum())
    print("Rows with distance <= 0:", (train["distance"] <= 0).sum())
    print("Rows with rate <= 0:", (train["posted_rate"] <= 0).sum())

    # Negative weights are impossible, so they look like typing mistakes.
    negative = train[train["weight"] < 0]
    normal = train[train["weight"] > 0]
    print("\nNegative weights in train:", len(negative), "| in validation:", (validation["weight"] < 0).sum())
    print("Lowest weight:", train["weight"].min())
    print("Median rate per mile, normal rows:  ", round(normal["rpm"].median(), 3))
    print("Median rate per mile, negative rows:", round(negative["rpm"].median(), 3))
    print("-> The prices look normal, so we treat the minus sign as a typo.")

    # Does the posted distance agree with the map coordinates?
    # Straight-line (great-circle) distance with the haversine formula.
    earth_radius_miles = 3958.8
    lat1 = np.radians(train["pickup_lat"])
    lat2 = np.radians(train["delivery_lat"])
    dlon = np.radians(train["delivery_lon"] - train["pickup_lon"])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    straight_line = 2 * earth_radius_miles * np.arcsin(np.sqrt(a))
    road_factor = train["distance"] / straight_line  # roads are longer than straight lines

    print("\nCorrelation between posted distance and straight-line distance:",
          round(train["distance"].corr(straight_line), 4))
    print("Typical road factor (median):", round(road_factor.median(), 3))
    print("Loads where distance is more than 1.5x the straight line:", int((road_factor > 1.5).sum()))
    print("Biggest road factor:", round(road_factor.max(), 2))

    # Chart: weight histogram and price per mile for normal vs negative weight
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.5))
    left.hist(train["weight"].dropna(), bins=80)
    left.axvline(0, color="red")
    left.set_title("Weight (lb): note the negative values")
    right.boxplot([normal["rpm"].clip(upper=6), negative["rpm"].clip(upper=6)], showfliers=False)
    right.set_xticks([1, 2])
    right.set_xticklabels(["weight > 0", "weight < 0"])
    right.set_title("Rate per mile")
    save_chart("01_weight_check.png")


# ----------------------------------------------------------------------------
# Step 3: the target (what we want to predict)
# ----------------------------------------------------------------------------
def look_at_target(train):
    print_title("3. The target: posted_rate")
    print(train["posted_rate"].describe().round(1).to_string())
    print("\nRate per mile, selected percentiles:")
    print(train["rpm"].quantile([0.01, 0.25, 0.50, 0.75, 0.99, 0.995, 0.999]).round(2).to_string())

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 3.5))
    a.hist(train["posted_rate"], bins=100)
    a.set_title("Posted rate ($)")
    b.hist(np.log10(train["posted_rate"]), bins=100)
    b.set_title("log10 of posted rate")
    c.hist(train["rpm"].clip(upper=8), bins=120)
    c.set_title("Rate per mile (values above 8 shown as 8)")
    save_chart("02_target_distribution.png")


# ----------------------------------------------------------------------------
# Step 4: what drives the price?
# ----------------------------------------------------------------------------
def look_at_price_drivers(train):
    print_title("4. What drives the price?")
    numbers = ["distance", "weight", "market_index", "quote_signal"]
    print("Correlation with posted_rate:")
    print(train[numbers].corrwith(train["posted_rate"]).round(3).to_string())
    print("\nCorrelation with rate per mile:")
    print(train[numbers].corrwith(train["rpm"]).round(3).to_string())

    print("\nBy equipment type:")
    by_equipment = train.groupby("equipment").agg(
        loads=("rpm", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rpm=("rpm", "median"),
    )
    print(by_equipment.round(2).to_string())

    # Chart: rate and rate per mile against distance (6000 random points)
    sample = train.sample(6000, random_state=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.scatter(sample["distance"], sample["posted_rate"], s=3, alpha=0.4)
    left.set_xlabel("distance (miles)")
    left.set_ylabel("posted rate ($)")
    left.set_title("Rate vs distance")
    right.scatter(sample["distance"], sample["rpm"].clip(upper=8), s=3, alpha=0.4)
    right.set_xlabel("distance (miles)")
    right.set_ylabel("rate per mile")
    right.set_title("Rate per mile vs distance")
    save_chart("03_rate_vs_distance.png")

    # Chart: rate per mile for each equipment type
    fig, ax = plt.subplots(figsize=(6, 3.5))
    types = list(by_equipment.index)
    ax.boxplot([train[train["equipment"] == t]["rpm"].clip(upper=5) for t in types], showfliers=False)
    ax.set_xticks(range(1, len(types) + 1))
    ax.set_xticklabels(types)
    ax.set_title("Rate per mile by equipment")
    save_chart("04_equipment.png")

    # Chart: median rate per mile across the range of each numeric column.
    # We ignore surge rows and bad weights so they do not distort the picture.
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, column in zip(axes, ["weight", "market_index", "quote_signal"]):
        data = train[(train["rpm"] < SURGE_LIMIT) & train[column].notna()]
        if column == "weight":
            data = data[data["weight"] > 0]
        data = data.assign(group=pd.qcut(data[column], 20, duplicates="drop"))
        grouped = data.groupby("group", observed=True).agg(x=(column, "median"), y=("rpm", "median"))
        ax.plot(grouped["x"], grouped["y"], marker="o")
        ax.set_xlabel(column)
        ax.set_ylabel("median rate per mile")
    save_chart("05_other_drivers.png")


# ----------------------------------------------------------------------------
# Step 5: time patterns
# ----------------------------------------------------------------------------
def look_at_time(train):
    print_title("5. Time patterns")
    monthly = train.groupby("month").agg(
        loads=("rpm", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rpm=("rpm", "median"),
        market_index=("market_index", "mean"),
    )
    print(monthly.round(3).to_string())

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 3.5))
    a.plot(monthly.index, monthly["median_rpm"], marker="o")
    a.set_title("Median rate per mile by month")
    b.plot(monthly.index, monthly["market_index"], marker="o")
    b.set_title("Average market index by month")
    by_weekday = train.groupby(train["date"].dt.dayofweek)["rpm"].median()
    c.bar(by_weekday.index, by_weekday.values)
    c.set_title("Median rate per mile by weekday (0 = Monday)")
    save_chart("06_time_patterns.png")


# ----------------------------------------------------------------------------
# Step 6: cities
# ----------------------------------------------------------------------------
def look_at_cities(train, validation):
    print_title("6. Cities")
    train_cities = set(train["pickup"]) | set(train["delivery"])
    validation_cities = set(validation["pickup"]) | set(validation["delivery"])
    new_cities = validation_cities - train_cities

    print("Cities in train:", len(train_cities), "| in validation:", len(validation_cities))
    print("Cities only in validation:", sorted(new_cities))
    touches_new = validation["pickup"].isin(new_cities) | validation["delivery"].isin(new_cities)
    print(f"Validation rows that use one of these new cities: {touches_new.sum()} ({touches_new.mean():.1%})")
    print("December chart route cities in train: Lexington =", "Lexington" in train_cities,
          "| Fort Wayne =", "Fort Wayne" in train_cities)

    by_city = train.groupby("pickup")["rpm"].median().sort_values()
    print("\nCheapest pickup cities (median rate per mile):")
    print(by_city.head(4).round(2).to_string())
    print("Most expensive pickup cities:")
    print(by_city.tail(4).round(2).to_string())


# ----------------------------------------------------------------------------
# Step 7: surge loads
# ----------------------------------------------------------------------------
def look_at_surges(train):
    print_title("7. Surge loads (rate per mile above 6)")
    train = train.copy()
    train["is_surge"] = train["rpm"] > SURGE_LIMIT

    print("Surge rows:", train["is_surge"].sum(), f"({train['is_surge'].mean():.2%} of all rows)")
    print("Average rate per mile of surge rows:", round(train[train["is_surge"]]["rpm"].mean(), 2))
    print("\nShare of loads that are surges, by month (%):")
    print((train.groupby("month")["is_surge"].mean() * 100).round(2).to_string())
    print("\nShare of loads that are surges, by equipment (%):")
    print((train.groupby("equipment")["is_surge"].mean() * 100).round(2).to_string())

    # Can a model tell surge loads from normal loads? If AUC is near 0.5 the
    # answer is "no": the surges look random to the model.
    features = train[["distance", "weight", "market_index", "quote_signal",
                      "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "month"]].copy()
    features["equipment_is_reefer"] = (train["equipment"] == "Reefer").astype(int)
    features["equipment_is_flatbed"] = (train["equipment"] == "Flatbed").astype(int)
    model = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_predict(model, features, train["is_surge"].astype(int), cv=folds, method="predict_proba")[:, 1]
    print("\nCan a model spot surges? AUC =", round(roc_auc_score(train["is_surge"], scores), 3), "(0.5 = pure guessing)")

    # How much error do the surges cause for a very simple price guess?
    simple_guess = train.groupby("equipment")["rpm"].transform("median") * train["distance"]
    squared_error = (train["posted_rate"] - simple_guess) ** 2
    share = squared_error[train["is_surge"]].sum() / squared_error.sum()
    print(f"Surge rows are {train['is_surge'].mean():.2%} of the data but {share:.0%} of the squared error.")

    plt.figure(figsize=(7, 3.5))
    plt.hist(train["rpm"].clip(upper=15), bins=150)
    plt.axvline(SURGE_LIMIT, color="red", linestyle="--")
    plt.yscale("log")
    plt.title("Rate per mile (log scale): long tail above 6")
    save_chart("07_surge_tail.png")


# ----------------------------------------------------------------------------
# Step 8: is validation different from training?
# ----------------------------------------------------------------------------
def compare_train_and_validation(train, validation):
    print_title("8. Train vs validation")
    columns = ["distance", "weight", "market_index", "quote_signal"]
    comparison = pd.DataFrame({
        "train_mean": train[columns].mean(),
        "validation_mean": validation[columns].mean(),
        "train_max": train[columns].max(),
        "validation_max": validation[columns].max(),
    })
    print(comparison.round(3).to_string())

    print("\nEquipment mix (%):")
    mix = pd.DataFrame({
        "train": train["equipment"].value_counts(normalize=True) * 100,
        "validation": validation["equipment"].value_counts(normalize=True) * 100,
    })
    print(mix.round(1).to_string())

    print("\nAverage market index per validation month:")
    print(validation.groupby("month")["market_index"].mean().round(3).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.5))
    left.hist(train["market_index"].dropna(), bins=60, alpha=0.6, label="train")
    left.hist(validation["market_index"].dropna(), bins=60, alpha=0.6, label="validation")
    left.set_title("Market index")
    left.legend()
    right.hist(train["quote_signal"].dropna(), bins=60, alpha=0.6, label="train")
    right.hist(validation["quote_signal"].dropna(), bins=60, alpha=0.6, label="validation")
    right.set_title("Quote signal")
    right.legend()
    save_chart("08_train_vs_validation.png")


# ----------------------------------------------------------------------------
# Step 9: summary
# ----------------------------------------------------------------------------
def print_summary():
    print_title("9. Key findings and what we do about them")
    print("""
 1. Distance is the main driver of price (correlation about 0.91).
    -> distance and distance-based features are the core of the model.
 2. Posted distance matches the map coordinates, apart from 214 odd loads.
    -> add straight-line distance and the distance ratio as features.
 3. Weight and market index raise the rate per mile gently. Quote signal is
    V-shaped (lowest near 1.9), so its straight-line correlation is about zero
    even though it matters. -> use a model that can learn curves, and keep the
    quote signal as a feature (raw and log).
 4. Reefer and Flatbed cost more per mile than Dry Van.
    -> keep equipment as a feature.
 5. Negative weights (292) look like typing mistakes.
    -> use the absolute value and add a flag column.
 6. Missing weight (300) and missing market index (374).
    -> fill with the training median and add flag columns.
 7. About 0.56% of loads are surges (above $6 per mile) that no feature explains.
    -> leave them out of training, but keep them when we evaluate.
 8. Eight cities appear only in validation.
    -> use coordinates and a model that copes with new categories.
 9. The data is a time series and the hidden set is the two months after training.
    -> validate by time (train on the past, test on the future), never randomly.
""")


def main():
    train, validation = load_data()
    overview(train, validation)
    check_data_quality(train, validation)
    look_at_target(train)
    look_at_price_drivers(train)
    look_at_time(train)
    look_at_cities(train, validation)
    look_at_surges(train)
    compare_train_and_validation(train, validation)
    print_summary()


if __name__ == "__main__":
    main()