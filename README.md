# MLOps - AI

# Customer-Churn-in-a-Telecommunications-Service

- Mohsen Mohebbi
- Mohsen_mohebbi@ymail.com

## Dataset Introduction:

The dataset is for binary classification and pertains to customer churn in a telecommunications service. The following two files are available:

- `dataset_v1.csv`: The baseline reference version for training; contains 400 samples.
- `dataset_v2.csv`: The second version with 480 samples, featuring a larger row count and distributional shift (drift) in several features; intended for data versioning and drift testing.

The target column is `churn`: a value of `0` indicates the customer stayed, and a value of `1` indicates the customer churned.

### Feature Columns:
- `tenure_months`: Customer tenure in months.
- `monthly_charges`: Monthly bill amount.
- `total_charges`: Total payments made to date.
- `num_services`: Number of active services.
- `support_tickets`: Number of support tickets submitted.
- `avg_session_minutes`: Average duration of each usage session.
- `login_frequency`: Number of logins per month.
- `contract_length`: Contract duration in months; values are `1`, `12`, or `24`.
- `payment_delay_days`: Number of days payment was delayed.
- `credit_score`: Credit score.
- `age`: Customer age.
- `num_dependents`: Number of dependents.


## Project Structure
```
project/
├── config/config.yaml          # Hyperparameters
├── data/raw/                   # Raw data
├── data/processed/             # Processed data
├── src/
│   ├── data/load_data.py       # TODO: Data loading
│   ├── features/build_features.py  # TODO: Feature engineering
│   ├── models/train_model.py   # TODO: Model training
│   ├── monitoring/drift_detection.py  # TODO: Drift detection
│   └── serving/app.py          # TODO: API serving
├── tests/                      # TODO: pytest tests
├── experiments/train_experiment.py  # TODO: Main pipeline
├── models/                     # Saved models
└── data_versions/metadata.json # Data versioning
```

> **Preprocessing**

1. Load the CSV file using `load_csv`, separating the `churn` column as `y` and the remaining 12 columns as `X`.
2. Split the data using `split_data` based on `test_size` and `random_state` defined in `config/config.yaml` (recommended: `test_size=0.2` and `random_state=42`).
3. Scale the features using `scale_features`; the feature scales vary significantly (e.g., `credit_score` vs. `num_services`). Use `method="standard"` for `logistic_regression` and `svm`. For `random_forest`, `none` can also be used.
4. Perform feature selection using `select_features` and `SelectKBest` based on ANOVA (`f_classif`). Since there are 12 features, set `feature_selection_k` to `10` to eliminate the two least impactful features. Ensure the scaler and selector are fit only on the training data.


> **Model Training Appropriate for this Dataset**

The problem is binary classification, and all three models defined in `src/models/train_model.py` are suitable for this data:

- `random_forest`: A solid baseline, insensitive to feature scaling.   
- `logistic_regression`: Highly interpretable after applying `StandardScaler`.   
- `svm`: Lightweight and fast on this dataset size after feature scaling.   

Define the model type and hyperparameters in `config.yaml` rather than hardcoding them. Evaluate using `accuracy` and `f1_score`; because the classes are not fully balanced, the F1-score carries greater importance.   

Train the model on `dataset_v1.csv` and keep `dataset_v2.csv` as the second version of the dataset / drifted data. In `v2`, the means of `monthly_charges` and `support_tickets` are higher, while `credit_score` is lower; these exact columns are suitable for the KS (Kolmogorov-Smirnov) and Mean Shift tests.    


> **Data & Experiment Versioning + Testing**

**Objective:** Ensure that data changes, experiments, and model quality are fully traceable and testable.

### Execution Steps:

#### Part 1: Data and Experiment Versioning
1. Create at least two versions of the data (e.g., `v1` and `v2`).
2. For each version, save the following metadata in `data_versions/metadata.json`:
   - `version_id`
   - `hash`
   - `description`
   - `n_rows`
   - `created_at`
3. Log at least 3 runs using MLflow; in each run, vary at least one of the following:
   - Data version
   - Model type
   - Hyperparameters
4. For each run, log the following:
   - `parameters`
   - `accuracy`
   - `F1`
   - `model artifact`

#### Part 2: Testing
5. Write the following tests using `pytest`:
   - Loading existing data
   - Proper error handling when the file is missing
   - Feature matrix shape verification
   - Model training execution




## Run
```bash
python experiments/train_experiment_basic.py
python experiments/train_experiment.py
pytest tests/ -v
uvicorn src.serving.app:app --reload

pip download -r requirements.txt -d ./wheels
pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 --implementation cp --abi cp312 -r requirements.txt -d ./wheels-linux

docker pull python:3.12-slim
docker build -t mlops-serving:v1 .

docker run -d -p 8000:8000 --name mlops-api mlops-serving:v1
docker logs mlops-api

# open in chorom
http://localhost:8000/docs

python -m src.monitoring.drift_detection
```
