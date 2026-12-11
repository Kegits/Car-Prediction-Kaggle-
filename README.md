# CarPrice AI — Used Car Valuation

A full-stack machine learning web app that predicts the resale value of a used
car from its specifications.

## Stack
- Backend: Flask (Python), scikit-learn, pandas, numpy
- Model: tuned Gradient Boosting Regressor (R² ≈ 0.97 on holdout)
- Frontend: Tailwind CSS + Chart.js (interactive analytics dashboard)

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py             # (re)train and save the model
python app.py               # serves on http://127.0.0.1:5000
```

## Deploy on Vercel

This repo is configured for zero-config Flask deployment on Vercel.

1. Push the repository to GitHub/GitLab/Bitbucket.
2. Import the repo at <https://vercel.com/new> (or run `vercel` with the Vercel CLI).
3. Deploy — Vercel detects Flask from `requirements.txt` and builds `app.py`
   as a single Python Function.

Included configuration:
- `vercel.json` — bundles `templates/`, the model `.pkl`, and `model_metrics.json`
  via `includeFiles`, and sets `maxDuration: 60`.
- `.python-version` — pins Python 3.13 to match the pinned package wheels.
- `.vercelignore` — keeps the notebook, dataset, and caches out of the upload.
- `random_forest_regression_model.pkl` and `model_metrics.json` are committed
  (not git-ignored) because the serverless function needs them at runtime.

Note: the first request after idle may take a few seconds to cold-start while
scikit-learn/pandas import and the model loads.

## API
- `GET  /health`        — service + model status
- `POST /api/predict`   — JSON prediction with confidence band
- `GET  /api/metrics`   — model metrics + chart data
- `POST /api/batch`     — batch prediction from CSV (max 5000 rows)

## Predict request body
```json
{
  "Year": 2016,
  "Present_Price": 8800,
  "Kms_Driven": 35000,
  "Owner": 0,
  "Fuel_Type": "Petrol",
  "Seller_Type": "Dealer",
  "Transmission": "Manual"
}
```

`Present_Price` is in **US dollars**. The trained model predicts USD; the original
Kaggle listings (rupees) are converted at training time.
