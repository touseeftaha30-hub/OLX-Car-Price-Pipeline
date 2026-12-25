"""Export trained scikit-learn Ridge Pipeline weights to a lightweight JSON file.

This lets the static Vercel web app (index.html) compute the exact same
predictions in the browser as car_price_pipeline.joblib — with zero backend
and without hitting Vercel's 250 MB serverless Python limit.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_pipeline.joblib"
DATA_PATH = BASE_DIR / "OLX_Car_Data_CSV.csv"
OUTPUT_PATH = BASE_DIR / "model_data.json"

NUMERIC_FEATURES = ["Year", "KMs Driven"]
CATEGORICAL_FEATURES = [
    "Brand",
    "Condition",
    "Fuel",
    "Model",
    "Registered City",
    "Transaction Type",
]


def predict_from_json(model_data: dict, row: dict) -> float:
    """Pure-Python mirror of the browser JavaScript inference formula."""
    total = float(model_data["intercept"])

    for col in model_data["numeric_features"]:
        spec = model_data["numeric"][col]
        raw = row.get(col)
        if raw is None or raw == "" or (isinstance(raw, float) and math.isnan(raw)):
            val = spec["imputer_mean"]
        else:
            val = float(raw)
        scaled = (val - spec["scaler_mean"]) / spec["scaler_scale"]
        total += scaled * spec["coef"]

    fill_value = model_data["categorical_fill_value"]
    for col in model_data["categorical_features"]:
        weights = model_data["categorical"][col]["weights"]
        raw = row.get(col)
        if raw is None or raw == "" or (isinstance(raw, float) and math.isnan(raw)):
            key = fill_value
        else:
            key = str(raw)
        total += weights.get(key, 0.0)

    return total


def main() -> None:
    pipe = joblib.load(MODEL_PATH)
    preprocessor = pipe.named_steps["preprocessor"]
    ridge = pipe.named_steps["model"]

    num_pipe = preprocessor.named_transformers_["num"]
    num_imputer = num_pipe.named_steps["imputer"]
    num_scaler = num_pipe.named_steps["scaler"]

    cat_pipe = preprocessor.named_transformers_["cat"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    cat_encoder = cat_pipe.named_steps["encoder"]

    coefs = ridge.coef_.tolist()
    numeric_spec: dict[str, dict[str, float]] = {}
    offset = 0
    for idx, col in enumerate(NUMERIC_FEATURES):
        numeric_spec[col] = {
            "imputer_mean": float(num_imputer.statistics_[idx]),
            "scaler_mean": float(num_scaler.mean_[idx]),
            "scaler_scale": float(num_scaler.scale_[idx]),
            "coef": float(coefs[offset]),
        }
        offset += 1

    categorical_spec: dict[str, dict] = {}
    for idx, col in enumerate(CATEGORICAL_FEATURES):
        categories = [str(c) for c in cat_encoder.categories_[idx]]
        weights = {}
        for cat in categories:
            weights[cat] = float(coefs[offset])
            offset += 1
        categorical_spec[col] = {
            "categories": sorted(categories),
            "weights": weights,
        }

    if offset != len(coefs):
        raise ValueError(f"Coefficient mismatch: consumed {offset}, expected {len(coefs)}")

    # Build Brand -> Models helper mapping restricted to encoder-known values
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    known_brands = set(categorical_spec["Brand"]["categories"])
    known_models = set(categorical_spec["Model"]["categories"])
    brand_models: dict[str, list[str]] = {}
    grouped = df.dropna(subset=["Brand", "Model"]).groupby("Brand")["Model"].unique()
    for brand, models in grouped.items():
        brand_str = str(brand)
        if brand_str in known_brands:
            filtered = sorted({str(m) for m in models if str(m) in known_models})
            if filtered:
                brand_models[brand_str] = filtered

    model_data = {
        "model_name": "OLX Used Car Price Predictor (Ridge Pipeline)",
        "intercept": float(ridge.intercept_),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_fill_value": str(cat_imputer.fill_value),
        "numeric": numeric_spec,
        "categorical": categorical_spec,
        "brand_models": brand_models,
        "all_models": categorical_spec["Model"]["categories"],
        "metrics": {
            "raw_rows": 24973,
            "cleaned_rows": 22837,
            "dropped_all_null_rows": 2136,
            "train_rows": 18269,
            "test_rows": 4568,
            "baseline_cv_rmse": 1623739.32,
            "default_ridge_cv_rmse": 1415043.53,
            "tuned_ridge_cv_rmse": 1396705.73,
            "test_rmse": 839573.21,
            "test_mae": 290111.83,
            "median_abs_residual": 135287.72,
            "test_r2": 0.4966,
            "cv_test_gap": -557132.52,
            "total_cv_fits": 50,
            "cv_folds": 5,
            "param_combos": 10,
            "random_state": 42,
            "best_params": {
                "model__alpha": 10.0,
                "preprocessor__num__imputer__strategy": "mean",
            },
        },
        "total_coefficients": len(coefs),
    }

    OUTPUT_PATH.write_text(json.dumps(model_data, indent=2), encoding="utf-8")
    print(f"Exported: {OUTPUT_PATH.name} ({OUTPUT_PATH.stat().st_size:,} bytes)")
    print(f"Total coefficients: {len(coefs)} | Intercept: {ridge.intercept_:,.2f} PKR")

    # --- Automated verification against car_price_pipeline.joblib ---
    # 1. Verify notebook demo car (2016 Toyota Corolla GLI)
    demo_car = {
        "Brand": "Toyota",
        "Condition": "Used",
        "Fuel": "Petrol",
        "Model": "Corolla GLI",
        "Registered City": "Lahore",
        "Transaction Type": "Cash",
        "Year": 2016,
        "KMs Driven": 65000,
    }
    sklearn_demo = float(pipe.predict(pd.DataFrame([demo_car]))[0])
    json_demo = predict_from_json(model_data, demo_car)
    demo_diff = abs(sklearn_demo - json_demo)
    print(f"Demo car sklearn: {sklearn_demo:,.2f} PKR | JSON: {json_demo:,.2f} PKR | diff: {demo_diff:.2e}")
    assert round(sklearn_demo, 2) == 1697016.71, f"Unexpected demo prediction: {sklearn_demo}"
    assert demo_diff < 1e-6, f"Demo mismatch: {demo_diff}"

    # 2. Verify 200 random rows from CSV (including NaNs) + 1 unseen-category row
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    sample_df = df[feature_cols].sample(n=200, random_state=42).copy()
    unseen_row = pd.DataFrame([{
        "Year": np.nan,
        "KMs Driven": np.nan,
        "Brand": "UnknownBrandXYZ",
        "Condition": "Used",
        "Fuel": "Electric",
        "Model": "FutureCar2099",
        "Registered City": np.nan,
        "Transaction Type": "Cash",
    }])
    check_df = pd.concat([sample_df, unseen_row], ignore_index=True)

    sklearn_preds = pipe.predict(check_df)
    json_preds = np.array([predict_from_json(model_data, row) for row in check_df.to_dict(orient="records")])
    max_diff = float(np.max(np.abs(sklearn_preds - json_preds)))
    print(f"Verified {len(check_df)} rows (incl. NaNs & unseen categories) | max abs diff: {max_diff:.2e} PKR")
    assert max_diff < 1e-6, f"Max diff too large: {max_diff}"

    print("ALL VERIFICATION CHECKS PASSED (0.00 PKR difference).")


if __name__ == "__main__":
    main()
