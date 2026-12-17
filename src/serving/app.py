"""
Model Serving Module

enter in terminal:

*******************************************
uvicorn src.serving.app:app --reload
*******************************************

"""

import time
import joblib
import json
import numpy as np
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import webbrowser


app = FastAPI(title="ML Model Serving API", version="1.0.0")

MODEL = None
METADATA = None


class PredictionRequest(BaseModel):
    features: List[float]


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    latency: float


def log_prediction(prediction: int, confidence: float, latency: float, log_path: str = "experiments/logs"):
    """Save structured JSON log for each prediction as required by MLOps workflow."""
    log_dir = Path(log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    version = METADATA.get("model_version", "unknown") if METADATA else "unknown"
    data_ver = METADATA.get("data_version", "unknown") if METADATA else "unknown"
    
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "model_version": version,
        "data_version": data_ver,
        "prediction": prediction,
        "confidence": confidence,
        "latency": latency
    }
    
    # Append to a daily or single json lines log file
    log_file = log_dir / "predictions.jsonl"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_data) + "\n")


@app.on_event("startup")
async def startup_event():
    """Load model on startup.
    - Load model.joblib and metadata.json from models/ directory
    """
    global MODEL, METADATA
    model_path = Path("models/model.joblib")
    meta_path = Path("models/metadata.json") 

    if not model_path.exists():
        raise RuntimeError(f"path {model_path} does not exist")

    MODEL = joblib.load(model_path)

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            METADATA = json.load(f)
    else:
        METADATA = {"model_version": "unknown"}
    webbrowser.open("http://127.0.0.1:8000/docs")


@app.get("/health")
def health_check():
    """Health check endpoint."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="model is NOT loaded")

    version = METADATA.get("model_version", "unknown") if METADATA else "unknown"
    return {
        "status": "healthy",
        "model_version": version
    }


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

    # Log prediction securely
    try:
        log_prediction(
            prediction=prediction_int,
            confidence=confidence,
            latency=latency,
            log_path="experiments/logs"
        )
    except Exception:
        pass  # Prevent logging errors from crashing the prediction response

    return PredictionResponse(
        prediction=prediction_int,
        confidence=confidence,
        latency=latency
    )
