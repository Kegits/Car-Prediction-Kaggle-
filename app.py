"""Flask backend for the Car Price Prediction app.

Serves the trained scikit-learn pipeline, prediction API, and analytics
endpoints consumed by the interactive frontend.
"""
import json
import math
import os
import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "random_forest_regression_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")

# Load metrics once at startup.
try:
    with open(METRICS_PATH) as f:
        METRICS = json.load(f)
except Exception:
    METRICS = {}

# Age at inference must be the car's true age today: a 2016 car is 10 years old
# in 2026, even though the training prices were collected in 2018. The model's
# learned age->retention curve transfers, so we feed current age (not data age).
CURRENT_YEAR = datetime.date.today().year

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# Load model once at startup.
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:  # pragma: no cover - surfaced in /health
    model = None
    _load_error = str(e)
else:
    _load_error = None

try:
    with open(METRICS_PATH) as f:
        METRICS = json.load(f)
except Exception:
    METRICS = {}


def _coerce(payload):
    year = int(payload["Year"])
    # Present_Price is entered in US dollars (the model is trained on USD prices).
    present_price = float(payload["Present_Price"])
    kms = int(payload["Kms_Driven"])
    owner = int(payload["Owner"])
    fuel = payload["Fuel_Type"]
    seller = payload["Seller_Type"]
    transmission = payload["Transmission"]

    if kms <= 0:
        raise ValueError("Kms_Driven must be positive")
    if present_price <= 0:
        raise ValueError("Present_Price must be positive")
    if year < 1990 or year > CURRENT_YEAR:
        raise ValueError(f"Year must be between 1990 and {CURRENT_YEAR}")

    row = {
        "Present_Price": present_price,
        "Kms_Driven": kms,
        "Owner": owner,
        "Fuel_Type": fuel,
        "Seller_Type": seller,
        "Transmission": transmission,
        "Car_Age": CURRENT_YEAR - year,
        "Log_Kms": math.log1p(kms),
    }
    return pd.DataFrame([row])


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", metrics=METRICS, current_year=CURRENT_YEAR)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok" if model is not None else "error",
            "model_loaded": model is not None,
            "error": _load_error,
            "model_name": METRICS.get("model_name"),
        }
    )


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify(METRICS)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503
    payload = request.get_json(silent=True) or request.form.to_dict()
    try:
        df = _coerce(payload)
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    try:
        pred = float(model.predict(df)[0])
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500
    if pred < 0:
        pred = 0.0
    # confidence band from test RMSE
    rmse = METRICS.get("test_rmse", 0.5)
    low = max(0.0, pred - rmse)
    high = pred + rmse
    return jsonify(
        {
            "prediction": round(pred, 2),
            "low": round(low, 2),
            "high": round(high, 2),
            "currency": "$ USD",
        }
    )


@app.route("/predict", methods=["POST"])
def predict_form():
    # Backwards-compatible form handler: redirect-style render.
    payload = request.form.to_dict()
    try:
        df = _coerce(payload)
        pred = float(model.predict(df)[0]) if model is not None else 0.0
    except Exception as e:
        return render_template("index.html", metrics=METRICS, error=str(e), current_year=CURRENT_YEAR)
    if pred < 0:
        pred = 0.0
    return render_template(
        "index.html",
        metrics=METRICS,
        prediction=round(pred, 2),
        inputs=payload,
        current_year=CURRENT_YEAR,
    )


@app.route("/api/batch", methods=["POST"])
def api_batch():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded (field 'file')"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    required = ["Year", "Present_Price", "Kms_Driven", "Owner", "Fuel_Type",
                "Seller_Type", "Transmission"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing columns: {missing}"}), 400
    if len(df) == 0:
        return jsonify({"error": "CSV has no rows"}), 400
    if len(df) > 5000:
        return jsonify({"error": "Max 5000 rows per batch"}), 400

    rows = []
    errors = []
    for i, r in df.iterrows():
        try:
            feat = _coerce(r.to_dict())
            pred = float(model.predict(feat)[0])
            if pred < 0:
                pred = 0.0
            rmse = METRICS.get("test_rmse", 0.5)
            rows.append({
                "index": int(i),
                "Year": int(r["Year"]),
                "Present_Price": float(r["Present_Price"]),
                "Kms_Driven": int(r["Kms_Driven"]),
                "Fuel_Type": str(r["Fuel_Type"]),
                "Seller_Type": str(r["Seller_Type"]),
                "Transmission": str(r["Transmission"]),
                "prediction": round(pred, 2),
                "low": round(max(0.0, pred - rmse), 2),
                "high": round(pred + rmse, 2),
            })
        except Exception as e:
            errors.append({"row": int(i), "error": str(e)})

    return jsonify({
        "count": len(rows),
        "predictions": rows,
        "errors": errors,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
