"""Tests for Model Training Module."""

import numpy as np
import pandas as pd
import pytest
from src.models.train_model import evaluate_model, get_model, train_model

print("TEST---------------")
class TestGetModel:
    """Tests for model creation."""

    def test_random_forest(self):
        """Test Random Forest model creation."""
        model = get_model(
            "random_forest", {"n_estimators": 10, "random_state": 42}
        )
        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_invalid_model_type(self):
        """Test that invalid model type raises ValueError."""
        with pytest.raises(ValueError):
            get_model("invalid_model_name", {})


class TestTrainModel:
    """Tests for model training."""

    def test_train_model(self):
        """Test model training completes and model is fitted."""
        X_train = pd.DataFrame(
            {"f1": np.random.randn(50), "f2": np.random.randn(50)}
        )
        y_train = pd.Series(np.random.choice([0, 1], size=50))

        model = get_model("random_forest", {"n_estimators": 5})
        fitted_model = train_model(model, X_train, y_train)

        assert fitted_model is not None
        assert hasattr(fitted_model, "predict")
        assert (
            hasattr(fitted_model, "classes_")
            or hasattr(fitted_model, "estimators_")
        )


class TestEvaluateModel:
    """Tests for model evaluation."""

    def test_evaluate_returns_metrics(self):
        """Test evaluation returns accuracy and f1_score."""
        X_train = pd.DataFrame(
            {"f1": np.random.randn(60), "f2": np.random.randn(60)}
        )
        y_train = pd.Series(np.random.choice([0, 1], size=60))

        X_test = pd.DataFrame(
            {"f1": np.random.randn(20), "f2": np.random.randn(20)}
        )
        y_test = pd.Series(np.random.choice([0, 1], size=20))

        model = get_model("random_forest", {"n_estimators": 5})
        fitted_model = train_model(model, X_train, y_train)

        metrics = evaluate_model(fitted_model, X_test, y_test)

        assert isinstance(metrics, dict)
        assert "accuracy" in metrics
        assert "f1_score" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["f1_score"] <= 1.0
