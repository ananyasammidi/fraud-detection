from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import os

from config.settings import settings
from src.models.predictor import FraudPredictor

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.PROJECT_VERSION,
    debug=settings.DEBUG,
)

predictor = FraudPredictor(model_path=settings.MODEL_PATH)

class TransactionData(BaseModel):
    features: list[float]

@app.post(f"{settings.API_PREFIX}/predict")
async def predict_fraud(data: TransactionData):
    try:
        input_array = np.array(data.features).reshape(1, -1)
        prediction = predictor.predict(input_array)
        return {"is_fraud": bool(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get(f"{settings.API_PREFIX}/health")
async def health_check():
    return {"status": "ok", "model_loaded": predictor.model is not None}
