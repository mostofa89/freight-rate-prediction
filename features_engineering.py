from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib as plt
from sklearn.impute import SimpleImputer

SOURCE_TRAIN = "data/train_test.csv"
SOURCE_VAL = "data/validation.csv"


def load_data(path : str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_datasets(frame : pd.DataFrame, fit : bool, medians : dict | None = None) -> tuple[pd.DataFrame, dict]:
    df = frame.copy()

    if "market_index" not in df.columns:
        df["market_index"] = 0.957502

    if "quote_signal" not in df.columns:
        df["quote_signal"] = 1.942758

    if "pickup_lat" not in df.columns:
        known = {
            ("Lexington", "pickup"): (36.99152, -84.99876),
            ("Fort Wayne", "pickup"): (41.31561, -85.36206),
            ("Lexington", "delivery"): (36.99152, -84.99876),
            ("Fort Wayne", "delivery"): (41.31561, -85.36206),
        }

        for side in ["pickup", "delivery"]:
            lats, lons = [], []
            for city in df[side]:
                lat, lon = known[(city, side)]
                lats.append(lat)
                lons.append(lon)

            df[f"{side}_lat"] = lats
            df[f"{side}_lon"] = lons

    for col in ["distance", "weight", "market_index", "quote_signal"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["weight_raw"] = df["weight"]
    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight"] = df["weight"].abs()
    df["weight_missing"] = df["weight"].isna().astype(int)

    df["market_index_missing"] = df["market_index"].isna().astype(int)
    df["quote_signal_log"] = np.log1p(df["quote_signal"])

    dt = pd.to_datetime(df["date"])
    df["date"] = dt.dt.date.astype(str)
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["dayofyear"] = dt.dt.dayofyear
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    df["dow"] = dt.dt.dayofweek
    df["quarter"] = dt.dt.quarter
    df["t"] = (dt - pd.Timestamp("2025-01-01")).dt.days

    # --- missing-value imputation ------------------------------------------
    if fit:
        med = {
            "weight": float(df["weight"].median()),
            "market_index": float(df["market_index"].median()),
        }

    else:
        med = medians

    df["weight_filled"] = df["weight"].fillna(med["weight"])
    df["market_index_filled"] = df["market_index"].fillna(med["market_index"])
    df["equipment"] = df["equipment"].astype(str).str.strip()

    # --- pairwise geo features ----------------------------------------------
    df["lat_mid"] = (df["pickup_lat"] + df["delivery_lat"]) / 2
    df["lon_mid"] = (df["pickup_lon"] + df["delivery_lon"]) / 2
    df["abs_dlat"] = (df["pickup_lat"] - df["delivery_lat"]).abs()
    df["abs_dlon"] = (df["pickup_lon"] - df["delivery_lon"]).abs()

    R = 3958.8
    p1 = np.radians(df["pickup_lat"])
    p2 = np.radians(df["delivery_lat"])
    dlon = np.radians(df["delivery_lon"] - df["pickup_lon"])
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    df["gc_distance"] = 2 * R * np.arcsin(np.sqrt(a))

    df["distance_ratio"] = df["distance"] / df["gc_distance"].replace(0, np.nan)
    df["distance_ratio"] = df["distance_ratio"].fillna(1.0)

     # --- interactions -----------------------------------------------------
    df["rpm_hint"] = df["quote_signal_log"] * df["distance"]
    df["weight_x_distance"] = df["weight_filled"] * df["distance"]
    df["mi_x_distance"] = df["market_index_filled"] * df["distance"]

    return df, med


FEATURES = [
    "distance",
    "weight_filled",
    "weight_missing",
    "weight_was_negative",
    "market_index_filled",
    "market_index_missing",
    "quote_signal",
    "quote_signal_log",
    "gc_distance",
    "distance_ratio",
    "lat_mid",
    "lon_mid",
    "abs_dlat",
    "abs_dlon",
    "t",
    "month",
    "day",
    "dayofyear",
    "weekofyear",
    "dow",
    "quarter",
    "rpm_hint",
    "weight_x_distance",
    "mi_x_distance",
    "equipment",
    "pickup",
    "delivery",
]

CATEGORICAL = ["equipment", "pickup", "delivery"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


def xy(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].copy()


@dataclass
class Bundle:
    """Everything the model needs for inference after fitting."""
    medians: dict
    model: object


if __name__ == "__main__":
    tr, med = clean_datasets(load_data(SOURCE_TRAIN), fit=True)
    print("train cleaned:", tr.shape)
    print("medians:", med)
    va, _ = clean_datasets(load_data(SOURCE_VAL), fit=False, medians=med)
    print("val cleaned:", va.shape)
    print("val weight<0 flag sum:", va["weight_was_negative"].sum())
    print("val weight<0 flag mean:", va["weight_was_negative"].mean())
    print("val weight<0 flag std:", va["weight_was_negative"].std())
    print(tr[FEATURES].head(3).to_string())
