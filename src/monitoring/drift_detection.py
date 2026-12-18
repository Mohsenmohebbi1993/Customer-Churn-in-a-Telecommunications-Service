"""
Data and Feature Drift Detection Module
"""

import json
from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class DriftDetector:
    def __init__(self, baseline_data: pd.DataFrame, threshold: float = 0.3):
        self.baseline_data = baseline_data
        self.threshold = threshold

    def detect_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        report = {
            "drift_detected": False,
            "affected_features": [],
            "features_detail": {},
            "severity": "LOW",
            "recommended_action": "No action needed. Distribution is stable."
        }
        
        drift_count = 0
        total_features = 0

        for col in self.baseline_data.columns:
            if col in current_data.columns and pd.api.types.is_numeric_dtype(self.baseline_data[col]):
                total_features += 1
                base_col = self.baseline_data[col].dropna()
                curr_col = current_data[col].dropna()

                ks_stat, p_value = ks_2samp(base_col, curr_col)
                
                std_base = base_col.std()
                mean_shift = 0.0
                if std_base > 0:
                    mean_shift = abs(curr_col.mean() - base_col.mean()) / std_base

                drift_score = float(ks_stat)
                has_drift = (drift_score > self.threshold) or (p_value < 0.05 and drift_score > 0.2)

                detail = {
                    "drift_score": round(drift_score, 4),
                    "p_value": round(float(p_value), 4),
                    "mean_shift": round(float(mean_shift), 4),
                    "is_drifted": bool(has_drift)
                }
                
                report["features_detail"][col] = detail

                if has_drift:
                    drift_count += 1
                    report["affected_features"].append(col)

        if drift_count > 0:
            report["drift_detected"] = True
            drift_ratio = drift_count / max(total_features, 1)
            
            if drift_ratio > 0.5:
                severity = "HIGH"
                action = "Critical drift detected. Retrain the model immediately with recent data."
            else:
                severity = "MEDIUM"
                action = "Moderate drift detected. Trigger alerts and monitor incoming batch."
            
            report["severity"] = severity
            report["recommended_action"] = action

        return report


if __name__ == "__main__":
    np.random.seed(42)
    baseline_df = pd.DataFrame({
        "feature_1": np.random.normal(0, 1, 1000),
        "feature_2": np.random.normal(5, 2, 1000)
    })

    current_df = pd.DataFrame({
        "feature_1": np.random.normal(1.2, 1, 500),
        "feature_2": np.random.normal(5.05, 2, 500)
    })

    detector = DriftDetector(baseline_data=baseline_df, threshold=0.3)
    results = detector.detect_drift(current_df)
    
    print(json.dumps(results, indent=2))
