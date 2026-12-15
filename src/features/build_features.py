"""
Feature Engineering Module
TODO: Implement the functions below
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif


def scale_features(X_train, X_test, method="standard"):
    """Scale features using the specified method.
    - method: "standard", "minmax", or "none"
    - Return (X_train_scaled, X_test_scaled, scaler)
    """
    if method in ("none", "None"):
        # retern x_tarin and x_test and scaler
        return X_train.copy(), X_test.copy(), None
    
    elif method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"method is : {method}. you select: 'standard', 'minmax', 'none'")

    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)


    if isinstance(X_train, pd.DataFrame):
        X_train_scaled = pd.DataFrame(train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(test_scaled, columns=X_test.columns, index=X_test.index)
    else:
        X_train_scaled = train_scaled
        X_test_scaled = test_scaled

    return X_train_scaled, X_test_scaled, scaler


def select_features(X_train, y_train, X_test, k=10):
    """Select top-k features using ANOVA F-value.
    TODO: Implement this function
    - Return (X_train_selected, X_test_selected, selector)
    """
    pass
