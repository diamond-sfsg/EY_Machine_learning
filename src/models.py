"""
Model registry and training utilities.

This module defines:
- Baseline model (Random Forest)
- Additional models for comparison
- A unified interface to retrieve models
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


# --------------------------------------------------
# Baseline Model
# --------------------------------------------------

def get_baseline_model(random_state: int = 42) -> RandomForestRegressor:
    """
    Return the competition baseline Random Forest model.

    Notes
    -----
    - Kept intentionally simple to match the baseline spirit.
    - Tree models do not require feature scaling.
    """

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
    )

    return model


# --------------------------------------------------
# Model Registry
# --------------------------------------------------

def get_models(random_state: int = 42):
    """
    Return a dictionary of models used for comparison.

    Models included
    ----------------
    Linear_Ridge : linear baseline (tests if features alone explain signal)
    RF_Baseline  : baseline random forest
    XGBoost      : gradient boosting tree model
    LightGBM     : fast gradient boosting tree model
    """

    models = {

        # Linear baseline
        "Linear_Ridge": Ridge(
            alpha=1.0
        ),

        # Baseline RF
        "RF_Baseline": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),

        # XGBoost
        "XGBoost": XGBRegressor(
            n_estimators=800,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        ),

        # LightGBM
        "LightGBM": LGBMRegressor(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
        ),
    }

    return models


# --------------------------------------------------
# Training Utility
# --------------------------------------------------

def train_model(model, X_train, y_train):
    """
    Fit a model and return the trained estimator.
    """
    model.fit(X_train, y_train)
    return model