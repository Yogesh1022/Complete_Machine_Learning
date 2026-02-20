"""
Real-Time House Price Prediction API
FastAPI REST API using the saved Simple Linear Regression model.

Run:
    pip install fastapi uvicorn
    uvicorn app:app --reload --host 0.0.0.0 --port 8000

Interactive docs:
    http://127.0.0.1:8000/docs

Predict endpoint:
    POST http://127.0.0.1:8000/predict
    Body (JSON): {"total_sqft": 1200}
"""

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── App instance ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="House Price Prediction API",
    description="Predicts Bengaluru house prices using a Simple Linear Regression model trained on total_sqft.",
    version="1.0.0",
)

# ── Load model once at startup ────────────────────────────────────────────────
MODEL_PATH = r"E:\Complete_Machine_Learning\Linear_regression\model\house_price_model.pkl"
model = joblib.load(MODEL_PATH)
print(f"✅ Model loaded from {MODEL_PATH}")


# ── Request / Response schemas (Pydantic) ─────────────────────────────────────
class PredictRequest(BaseModel):
    total_sqft: float = Field(..., gt=0, description="Total area of the house in square feet (must be > 0)")

    class Config:
        json_schema_extra = {"example": {"total_sqft": 1200}}


class PredictResponse(BaseModel):
    total_sqft: float
    predicted_price_lakhs: float
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", summary="Health check")
def home():
    return {
        "message": "House Price Prediction API is running",
        "docs": "Visit /docs for interactive Swagger UI",
    }


@app.post("/predict", response_model=PredictResponse, summary="Predict house price")
def predict(payload: PredictRequest):
    try:
        input_df = pd.DataFrame({"total_sqft": [payload.total_sqft]})
        log_price = model.predict(input_df)[0]
        predicted_price = round(float(np.expm1(log_price)), 2)

        return PredictResponse(
            total_sqft=payload.total_sqft,
            predicted_price_lakhs=predicted_price,
            message=f"Estimated house price: ₹{predicted_price} Lakhs",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Local dev runner ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
