"""
Model Training Module
"""
import os
import json
import joblib
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


def get_model(model_type, params):
    """Get a model instance based on type and parameters.
    TODO: Implement this function
    - model_type: "random_forest", "logistic_regression", or "svm"
    - Return the initialized model
    """
    if params is None:
        params = {}
        
    model_type = model_type.lower()

    if model_type == "random_forest":
        return RandomForestClassifier(**params)
    elif model_type == "logistic_regression":
        return LogisticRegression(**params)
    elif model_type == "svm":
        return SVC(**params)
    else:
        raise  (ValueError(f"model type: {model_type}. select 'random_forest', 'logistic_regression', 'svm'."))


def train_model(X_train, y_train, model_type, params=None):
    """Train a model.
    - Return the trained model
    """
    model = get_model(model_type, params)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained model.
    TODO: Implement this function
    - Return dict with "accuracy" and "f1_score"
    """
    pass


def save_model(model, metrics, data_version, model_version, output_dir="models"):
    """Save model and its metadata.
    TODO: Implement this function
    - Save model as model.joblib
    - Save metadata.json with: model_version, created_at, data_version, metric
    """
    pass
