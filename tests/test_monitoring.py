"""
Tests for Monitoring Module
TODO: Write pytest tests for the following cases:
"""
import pytest
import numpy as np

# TODO: Import your functions
from src.monitoring.drift_detection import detect_drift_ks, detect_drift_mean_shift



print("TEST---------------")
class TestDriftDetection:
    """Tests for drift detection."""

    def test_no_drift_same_distribution(self):
        """Test no drift when reference and current are the same."""
        np.random.seed(42)
        ref_data = np.random.normal(loc=0.0, scale=1.0, size=200)
        curr_data = np.random.normal(loc=0.0, scale=1.0, size=200)

        result = detect_drift_ks(ref_data, curr_data)
        assert result["drift_detected"] is False

    def test_drift_different_distributions(self):
        """Test drift detected for shifted distribution."""
        np.random.seed(42)
        ref_data = np.random.normal(loc=0.0, scale=1.0, size=200)
        curr_data = np.random.normal(loc=5.0, scale=1.0, size=200)

        result = detect_drift_ks(ref_data, curr_data)
        assert result["drift_detected"] is True

    def test_ks_result_structure(self):
        """Test that KS result has correct keys."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = detect_drift_ks(data, data)

        assert isinstance(result, dict)
        required_keys = {"method", "statistic", "p_value", "drift_detected"}
        assert required_keys.issubset(result.keys())
        assert isinstance(result["drift_detected"], (bool, np.bool_))

