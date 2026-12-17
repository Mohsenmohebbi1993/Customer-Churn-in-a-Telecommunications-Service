"""
Training Experiment Script
TODO: Implement the full pipeline below
Read config and run: load data -> features -> train -> evaluate -> save
"""
import os
import sys
from pathlib import Path
import mlflow
import mlflow.sklearn

import subprocess
import time
import webbrowser


# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# TODO: Import your modules
from src.data.load_data import load_config, load_csv, split_data, create_data_version
from src.features.build_features import scale_features, select_features
from src.models.train_model import get_model, train_model, evaluate_model, save_model


def run_pipeline(config_path="config/config.yaml"):
    """Run the full ML pipeline.
    TODO: Implement the following steps:
    1. Load config from config.yaml
    2. Load data from CSV (or generate sample data if file not found)
    3. Create data version (v1)
    4. Split data into train/test
    5. Scale features
    6. Select features
    7. Train model
    8. Evaluate model
    9. Save model with metadata
    10. Print results
    """
    subprocess.Popen(["mlflow", "server", "--host", "127.0.0.1", "--port", "5000"])
    time.sleep(2)
    #======================================
    # 1. Load config from config.yaml
    #======================================
    config =load_config(config_path)

    ROW_PATH = config["data"]["raw_path"]
    PROCESSED_PATH = config["data"]["processed_path"]
    TEST_SIZE = config["data"]["test_size"]
    RANDOM_STATE = config["data"]["random_state"]
    TARGET = config["data"]["target"]
    TYPE_MODEL = config["model"]["type"]
    PARAMS = config["model"][TYPE_MODEL]
    FEATURES_SCALING = config["features"]["scaling"]
    FEATURES_FEATURE_SELECTION_K = config["features"]["feature_selection_k"]
    EXPERIMENTS_MLFLOW_TRACKING_URI = config["experiments"]["mlflow_tracking_uri"]
    EXPERIMENTS_EXPERIMENT_NAME = config["experiments"]["experiment_name"]
    MONITORING_DRIFT_THRESHOLD = config["monitoring"]["drift_threshold"]
    MONITORING_LOG_PATH = config["monitoring"]["log_path"]
    # print(f"ROW_PATH {ROW_PATH}")
    # print(f"PROCESSED_PATH {PROCESSED_PATH}")
    # print(f"TEST_SIZE {TEST_SIZE}")
    # print(f"RANDOM_STATE {RANDOM_STATE}")
    # print(f"TARGET {TARGET}")
    # print(f"TYPE_MODEL {TYPE_MODEL}")
    # print(f"PARAMS {PARAMS}")
    # print(f"FEATURES_SCALING {FEATURES_SCALING}")
    # print(f"FEATURES_FEATURE_SELECTION_K {FEATURES_FEATURE_SELECTION_K}")
    # print(f"EXPERIMENTS_MLFLOW_TRACKING_URI {EXPERIMENTS_MLFLOW_TRACKING_URI}")
    # print(f"EXPERIMENTS_EXPERIMENT_NAME {EXPERIMENTS_EXPERIMENT_NAME}")
    # print(f"MONITORING_DRIFT_THRESHOLD {MONITORING_DRIFT_THRESHOLD}")
    # print(f"MONITORING_LOG_PATH {MONITORING_LOG_PATH}")

    mlflow.set_tracking_uri(EXPERIMENTS_MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENTS_EXPERIMENT_NAME)
    #======================================
    # 2. Load data from CSV (or generate sample data if file not found)
    #======================================
    try:

        LIST_FILE = os.listdir(ROW_PATH)
        LIST_FILE = [f for f in LIST_FILE if LIST_FILE and f.lower().endswith('.csv')]
        if len(LIST_FILE) > 0:
            # print(f"file name: {LIST_FILE}")

            PATH_DATA_CSV = os.path.join(ROW_PATH, LIST_FILE[0])
            df = load_csv(PATH_DATA_CSV)

            # print(df.head(5))
        else:
            raise  ValueError(f"PATH is NOT true for data")
    except:
        raise  ValueError(f"PATH is NOT true for data")

    #======================================
    # 3. Create data version (v1)
    #======================================
    metadata_path = config["data"].get("metadata_path", "data_versions/metadata.json")
    create_data_version(df, version_id="v1", description="Initial dataset version")

    #======================================
    # 4. Split data into train/test
    #======================================
    X_train, X_test, y_train, y_test = split_data(df, TARGET, TEST_SIZE, RANDOM_STATE)
    # print(X_train.head(2))

    #======================================
    # 5. Scale features
    #======================================
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, method=FEATURES_SCALING)

    #======================================
    # 6. Select features
    #======================================
    X_train_sel, X_test_sel, selector = select_features(X_train_scaled, y_train, X_test_scaled, k=FEATURES_FEATURE_SELECTION_K)

    with mlflow.start_run():
        #======================================
        # 7. Train model
        #======================================
        model = train_model(X_train_sel, y_train, TYPE_MODEL, PARAMS)

        #======================================
        # 8. Evaluate model
        #======================================
        metrics = evaluate_model(model, X_test_sel, y_test)

        #======================================
        # MLflow Log: Parameters, Metrics, Model Artifact
        #======================================
        mlflow.log_param("model_type", TYPE_MODEL)
        mlflow.log_param("scaling", FEATURES_SCALING)
        mlflow.log_param("k_features", FEATURES_FEATURE_SELECTION_K)
        for param_name, param_val in PARAMS.items():
            mlflow.log_param(param_name, param_val)

        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("f1_score", metrics["f1_score"])

        mlflow.sklearn.log_model(model, artifact_path="model", serialization_format="cloudpickle")

        #======================================
        # 9. Save model with metadata
        #======================================
        save_model(model=model, metrics=metrics, data_version="v1", model_version="v1", output_dir="models")

        #======================================
        # 10. Print results
        #======================================
        print("Pipeline executed successfully.")
        print(f"Model Type: {TYPE_MODEL}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
    
    webbrowser.open("http://localhost:5000")


if __name__ == "__main__":
    run_pipeline()
