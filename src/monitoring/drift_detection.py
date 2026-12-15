"""
Monitoring & Drift Detection Module
TODO: Implement the functions below

NOTE: Do NOT store sensitive information in logs.
"""
import json
import os
from datetime import datetime

import numpy as np
from scipy import stats


def log_prediction(prediction, confidence, latency, log_path="experiments/logs"):
    """Log a prediction with structured JSON format.
    - Create a log entry with: timestamp, latency, prediction, confidence
    - Append to a daily log file (predictions_YYYY-MM-DD.json)
    - Do NOT store sensitive info (user_id, raw features, etc.)
    """
    os.makedirs(log_path, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(log_path, f"predictions_{today}.json")

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "latency": float(latency),
        "prediction": int(prediction) if isinstance(prediction, (np.integer, int)) else float(prediction),
        "confidence": float(confidence)
        }

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    return log_entry


def detect_drift_ks(reference_data, current_data, threshold=0.05):
    """Detect drift using Kolmogorov-Smirnov test.
    - Return dict with: method, statistic, p_value, drift_detected
    """
    ref = np.asarray(reference_data).ravel()
    curr = np.asarray(current_data).ravel()
    stat, p_value = stats.ks_2samp(ref, curr)
    drift_detected = bool(p_value < threshold)

    return {
        "method": "kolmogorov_smirnov",
        "statistic": float(stat),
        "p_value": float(p_value),
        "drift_detected": drift_detected}



def detect_drift_mean_shift(reference_data, current_data, threshold=0.1):
    """Detect drift using mean shift detection.
    - Return dict with: method, reference_mean, current_mean, drift_detected
    """
    ref = np.asarray(reference_data).ravel()
    curr = np.asarray(current_data).ravel()

    ref_mean = float(np.mean(ref))
    curr_mean = float(np.mean(curr))

    if ref_mean != 0:
        relative_shift = abs(curr_mean - ref_mean) / abs(ref_mean)
    else:
        relative_shift = abs(curr_mean - ref_mean)

    drift_detected = bool(relative_shift > threshold)

    return {
        "method": "mean_shift",
        "reference_mean": ref_mean,
        "current_mean": curr_mean,
        "relative_shift": float(relative_shift),
        "drift_detected": drift_detected}
