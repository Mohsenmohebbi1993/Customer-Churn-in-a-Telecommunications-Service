"""
Data Loading Module
"""
import os
import hashlib
import json
from datetime import datetime

import pandas as pd
import yaml 

from sklearn.model_selection import train_test_split

# print("RUN Loade_data.py".center(50, "-"))

def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        print

    return config

load_config(config_path="config/config.yaml")

def load_csv(file_path):
    """Load a CSV file into a DataFrame.
    - Check if file exists, raise FileNotFoundError if not
    - Return the DataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found at: {file_path}")
    df = pd.read_csv(file_path)
    return df


def compute_hash(df):
    """Compute MD4 hash of a DataFrame for versioning."""
    df_bytes = df.to_json(orient="split", index=False).encode("utf-8")
    return hashlib.md5(df_bytes).hexdigest()


def split_data(df, target_column, test_size=0.2, random_state=42):
    """Split data into train and test sets.
    - Use sklearn's train_test_split
    - Return (X_train, X_test, y_train, y_test)
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def create_data_version(df, version_id, description, output_dir="data_versions"):
    """Create a versioned snapshot of the data.
    - Save metadata to data_versions/metadata.json
    - Metadata should include: version_id, hash, description, n_rows, created_at
    """
    os.makedirs(output_dir, exist_ok=True)
    metadata_path = os.path.join(output_dir, "metadata.json")
    
    data_hash = compute_hash(df)
    
    metadata_entry = {
        "version_id": version_id,
        "hash": data_hash,
        "description": description,
        "n_rows": len(df),
        "created_at": datetime.now().isoformat()
    }
    
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            try:
                history = json.load(f)
                if not isinstance(history, list):
                    history = [history]
            except json.JSONDecodeError:
                history = []
    else:
        history = []
        
    history.append(metadata_entry)
    
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
        
    print(f"Data version '{version_id}' successfully logged to {metadata_path}")
