"""
Model Serving Module
TODO: Implement the endpoints below
"""
import time
import joblib
import json
import numpy as np
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List


app = FastAPI(title="ML Model Serving API", version="1.0.0")

MODEL = None
METADATA = None


class PredictionRequest(BaseModel):
    features: List[float]


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    latency: float


@app.on_event("startup")
async def startup_event():
    """Load model on startup.
    - Load model.joblib and metadata.json from models/ directory
    """
    global MODEL, METADATA
    model_path = Path("models/model.joblib")
    meta_path = Path("models/metadata.json") 

    if not model_path.exists():
        raise RuntimeError(f"path {model_path} is not true")

    MODEL = joblib.load(model_path)

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            METADATA = json.load(f)
    else:
        METADATA = {"model_version": "unknown"}



@app.get("/health")
def health_check():
    """Health check endpoint.
    - Return status and model_version
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="model is NOT run")

    version = METADATA.get("model_version", "unknown") if METADATA else "unknown"
    return {
        "status": "healthy",
        "model_version": version}




@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    input_data = np.array(request.features, dtype=float).reshape(1, -1)
    if hasattr(MODEL, "n_features_in_") and input_data.shape[1] != MODEL.n_features_in_:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {MODEL.n_features_in_} features, but got {input_data.shape[1]}")

    start_time = time.perf_counter()
    pred = MODEL.predict(input_data)[0]
    latency = time.perf_counter() - start_time

    if hasattr(MODEL, "predict_proba"):
        confidence = float(np.max(MODEL.predict_proba(input_data)[0]))
    else:
        confidence = 1.0

    prediction_int = int(pred)

    log_prediction(
        prediction=prediction_int,
        confidence=confidence,
        latency=latency,
        log_path="experiments/logs")

    return PredictionResponse(
        prediction=prediction_int,
        confidence=confidence,
        latency=latency)

