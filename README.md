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

## API
- `GET  /health`        — service + model status
- `POST /api/predict`   — JSON prediction with confidence band
- `GET  /api/metrics`   — model metrics + chart data
- `POST /api/batch`     — batch prediction from CSV (max 5000 rows)

## Predict request body
```json
{
  "Year": 2016,
  "Present_Price": 7.5,
  "Kms_Driven": 35000,
  "Owner": 0,
  "Fuel_Type": "Petrol",
  "Seller_Type": "Dealer",
  "Transmission": "Manual"
}
```
