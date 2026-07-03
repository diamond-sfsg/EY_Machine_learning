from __future__ import annotations

from __future__ import annotations

import json
import os
from copy import deepcopy

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import TARGETS
from src.final_features import TARGET_FEATURE_SETS

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BEST_PARAMS_PATH = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "results",
    "hyperparameter_tuning",
    "best_params_all_targets.csv",
)

DEFAULT_MODEL_NAME = "XGBoost_Tuned"
DEFAULT_PARAMS = {
    "n_estimators": 200,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "min_child_weight": 5,
    "gamma": 0.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
}


def _load_best_tuned_models() -> dict[str, tuple[str, dict]]:
    if not os.path.exists(BEST_PARAMS_PATH):
        return {}

    df = pd.read_csv(BEST_PARAMS_PATH)
    if df.empty:
        return {}

    best_rows = (
        df.sort_values(["Parameter", "Best_Search_R2"], ascending=[True, False])
        .groupby("Parameter", as_index=False)
        .head(1)
    )

    selected = {}
    for _, row in best_rows.iterrows():
        selected[row["Parameter"]] = (
            row["Model"],
            json.loads(row["Best_Params_JSON"]),
        )
    return selected


def _normalise_model_params(model_name: str, params: dict, random_state: int) -> dict:
    params = deepcopy(params)
    params["random_state"] = random_state

    if model_name in {"XGBoost_Tuned", "XGBoost"}:
        params.setdefault("objective", "reg:squarederror")
        params.setdefault("n_jobs", -1)
        params.setdefault("tree_method", "hist")
        return params

    if model_name in {"LightGBM_Tuned", "LightGBM"}:
        params.setdefault("n_jobs", -1)
        params.setdefault("verbose", -1)
        return params

    if model_name in {"RF_Tuned", "RF_Baseline"}:
        params.setdefault("n_jobs", -1)
        return params

    return params


def build_model(model_name: str, params: dict):
    if model_name in {"XGBoost_Tuned", "XGBoost"}:
        return XGBRegressor(**params)
    if model_name in {"LightGBM_Tuned", "LightGBM"}:
        return LGBMRegressor(**params)
    if model_name in {"RF_Tuned", "RF_Baseline"}:
        return RandomForestRegressor(**params)
    raise ValueError(f"Unsupported model for target profile: {model_name}")


def build_target_profiles(random_state: int = 42) -> dict[str, dict]:
    tuned = _load_best_tuned_models()
    profiles = {}

    for target in TARGETS:
        model_name, params = tuned.get(
            target,
            (DEFAULT_MODEL_NAME, deepcopy(DEFAULT_PARAMS)),
        )
        params = _normalise_model_params(model_name, params, random_state=random_state)

        profiles[target] = {
            "target": target,
            "feature_set": TARGET_FEATURE_SETS[target],
            "transform": "identity",
            "model_name": model_name,
            "params": params,
        }

    return profiles


def build_estimator_for_profile(profile: dict):
    model = build_model(profile["model_name"], profile["params"])
    if profile.get("transform") == "standard_scale":
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    return model


TARGET_PROFILES = build_target_profiles()
