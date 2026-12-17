"""
Tests for Data Loading Module
TODO: Write pytest tests for the following cases:
"""
import pytest
import pandas as pd
import numpy as np
import os

from src.data.load_data import load_csv, split_data, compute_hash

print("TEST---------------")
# class TestLoadData:
#     """TODO: Implement tests for data loading."""

#     def test_load_csv_existing_file(self, tmp_path):
#         """Test loading an existing CSV file.
#         TODO: Create a temp CSV, load it, check shape
#         """
#         d = tmp_path / "sub"
#         d.mkdir()
#         file_path = d / "test.csv"
        
#         df_sample = pd.DataFrame({
#             "col1": [1, 2, 3, 4, 5],
#             "col2": [10, 20, 30, 40, 50],
#             "target": [0, 1, 0, 1, 0]
#         })
#         df_sample.to_csv(file_path, index=False)

#         loaded_df = load_csv(str(file_path))
#         assert isinstance(loaded_df, pd.DataFrame)
#         assert loaded_df.shape == (5, 3)

#     def test_load_csv_missing_file(self):
#         """Test that FileNotFoundError is raised for missing file.
#         TODO: Call load_csv with nonexistent file, expect exception
#         """
#         with pytest.raises((FileNotFoundError, Exception)):
#             load_csv("nonexistent_file_path_12345.csv")

#     def test_compute_hash(self):
#         """Test hash computation is deterministic.
#         TODO: Compute hash twice on same data, check they match
#         """
#         df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
#         hash1 = compute_hash(df)
#         hash2 = compute_hash(df)
#         assert hash1 == hash2
#         assert isinstance(hash1, str)
#         assert len(hash1) > 0


# class TestSplitData:
#     """TODO: Implement tests for data splitting."""

#     def test_split_returns_four_elements(self):
#         """Test that split_data returns (X_train, X_test, y_train, y_test).
#         TODO: Split sample data, check len(result) == 4
#         """
#         df = pd.DataFrame({
#             "f1": range(100),
#             "f2": range(100, 200),
#             "target": [0, 1] * 50
#         })
#         result = split_data(df, target_col="target", test_size=0.2, random_state=42)
#         assert len(result) == 4
#         X_train, X_test, y_train, y_test = result
#         assert len(X_train) + len(X_test) == 100

#     def test_split_sizes(self):
#         """Test that split sizes are correct with test_size=0.2.
#         TODO: Check train has 80% and test has 20% of samples
#         """
#         df = pd.DataFrame({
#             "f1": range(100),
#             "target": [0, 1] * 50
#         })
#         X_train, X_test, y_train, y_test = split_data(df, target_col="target", test_size=0.2, random_state=42)
#         assert len(X_train) == 80
#         assert len(X_test) == 20

#     def test_split_reproducible(self):
#         """Test that splitting is reproducible with same random_state.
#         TODO: Split twice with same random_state, check results match
#         """
#         df = pd.DataFrame({
#             "f1": range(100),
#             "target": [0, 1] * 50
#         })
#         res1 = split_data(df, target_col="target", test_size=0.2, random_state=42)
#         res2 = split_data(df, target_col="target", test_size=0.2, random_state=42)
        
#         pd.testing.assert_frame_equal(res1[0], res2[0])
#         pd.testing.assert_frame_equal(res1[1], res2[1])
#         pd.testing.assert_series_equal(res1[2], res2[2])
#         pd.testing.assert_series_equal(res1[3], res2[3])
