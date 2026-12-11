"""Train and persist the best car-price regression model.

Run:  python train.py
Outputs:
  - random_forest_regression_model.pkl  (best fitted sklearn Pipeline)
  - model_metrics.json                 (metrics + chart data for the UI)
"""
import json
import math
import os
import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = "car data.csv"
# The Kaggle listings are priced in Indian rupees (lakhs). Convert to USD so the
# model predicts US dollars directly. 1 lakh = 100,000 INR. Adjust the rate below
# to keep values current.
INR_PER_USD = 85.0
USD_PER_LAKH = 100_000.0 / INR_PER_USD
MODEL_PATH = "random_forest_regression_model.pkl"
METRICS_PATH = "model_metrics.json"


def load_and_engineer(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.copy()
    # Car age MUST be measured relative to the year the prices were collected,
    # not today's date. The listings are from <=2018, so a 2016 car is ~2 years
    # old in the data (retains ~80%); measuring against 2026 would wrongly label
    # it 10 years old and teach the model that old cars keep most of their value.
    data_year = int(df["Year"].max())
    df["Car_Age"] = data_year - df["Year"]
    df["Log_Kms"] = np.log1p(df["Kms_Driven"])
    # Convert the rupee-denominated prices to USD.
    df["Present_Price"] = df["Present_Price"] * USD_PER_LAKH
    df["Selling_Price"] = df["Selling_Price"] * USD_PER_LAKH
    df = df.drop(columns=["Car_Name", "Year"])
    return df, data_year


def build_preprocessor():
    numeric = ["Present_Price", "Kms_Driven", "Owner", "Car_Age", "Log_Kms"]
    categorical = ["Fuel_Type", "Seller_Type", "Transmission"]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    return pre, numeric, categorical


def main():
    df, data_year = load_and_engineer()
    X = df.drop(columns=["Selling_Price"])
    y = df["Selling_Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pre, numeric, categorical = build_preprocessor()

    candidates = {
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "reg__n_estimators": [200, 400, 600],
                "reg__max_depth": [None, 10, 20, 30],
                "reg__min_samples_split": [2, 5, 10],
                "reg__min_samples_leaf": [1, 2, 4],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "reg__n_estimators": [200, 400],
                "reg__learning_rate": [0.05, 0.1],
                "reg__max_depth": [3, 4, 5],
                "reg__subsample": [0.8, 1.0],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "reg__max_iter": [200, 400],
                "reg__learning_rate": [0.05, 0.1],
                "reg__max_depth": [None, 6, 10],
                "reg__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
    }

    best = None  # (name, pipeline, score, search)
    for name, (reg, grid) in candidates.items():
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        search = RandomizedSearchCV(
            pipe,
            param_distributions=grid,
            n_iter=8,
            cv=3,
            scoring="r2",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        score = search.best_score_
        print(f"{name}: CV R2 = {score:.4f}  best={search.best_params_}")
        if best is None or score > best[2]:
            best = (name, search.best_estimator_, score, search)

    name, pipeline, cv_score, search = best
    print(f"Selected model: {name} (CV R2 {cv_score:.4f})")

    pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = math.sqrt(mean_squared_error(y_test, pred))
    print(f"Test R2={r2:.4f} MAE={mae:.4f} RMSE={rmse:.4f}")

    # feature importance
    reg = pipeline.named_steps["reg"]
    pre_fitted = pipeline.named_steps["pre"]
    feature_names = list(pre_fitted.get_feature_names_out())
    if hasattr(reg, "feature_importances_"):
        importances = reg.feature_importances_.tolist()
    else:
        importances = [0.0] * len(feature_names)
    fi = sorted(
        [{"feature": f, "importance": float(i)} for f, i in zip(feature_names, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )[:15]

    # chart payloads
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.arange(len(y_test))
    # sample up to 200 points for scatter
    if len(idx) > 200:
        idx = rng.choice(idx, size=200, replace=False)
    actual_sample = [float(x) for x in np.asarray(y_test)[idx]]
    pred_sample = [float(x) for x in np.asarray(pred)[idx]]

    residuals = (np.asarray(y_test) - np.asarray(pred)).tolist()
    # histogram of residuals
    hist, edges = np.histogram(residuals, bins=20)
    residual_hist = {
        "counts": [int(c) for c in hist],
        "edges": [float(e) for e in edges],
    }

    # error by car age
    ages = X_test["Car_Age"].to_numpy()
    age_groups = {}
    for a, act, pr in zip(ages, y_test, pred):
        age_groups.setdefault(int(a), []).append(abs(float(act) - float(pr)))
    error_by_age = [
        {"age": a, "mae": float(np.mean(v))} for a, v in sorted(age_groups.items())
    ]

    metrics = {
        "model_name": name,
        "cv_r2": float(cv_score),
        "test_r2": float(r2),
        "test_mae": float(mae),
        "test_rmse": float(rmse),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "data_reference_year": data_year,
        "currency": "USD",
        "inr_per_usd": INR_PER_USD,
        "feature_importance": fi,
        "scatter": {"actual": actual_sample, "predicted": pred_sample},
        "residual_hist": residual_hist,
        "error_by_age": error_by_age,
        "feature_columns": list(X.columns),
    }

    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
