from __future__ import annotations

"""
Hyperparameter tuning for RF / XGBoost / LightGBM.

Project structure assumed:
- data/processed/df_fe.csv
- src/evaluate.py
- output -> experiments/results/hyperparameter_tuning/

This script:
1. loads df_fe.csv
2. tunes RF / XGB / LGBM for each target
3. evaluates best model on train/test + CV
4. saves results to CSV
"""

import sys
from pathlib import Path

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import json
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.evaluate import (
    evaluate_train_test,
    cross_validate_model,
    build_result_row,
    results_to_dataframe,
)
from src.target_profiles import TARGET_PROFILES

# ======================================================
# Config
# ======================================================

RANDOM_STATE = 42
TEST_SIZE = 0.30
N_ITER = 20          # number of random search trials per model
CV_TUNING = 3        # CV folds inside RandomizedSearchCV
CV_EVAL = 5          # final CV evaluation folds

INPUT_FEATURE_TABLE = Path("data/processed/df_final.csv")
OUTPUT_DIR = Path("experiments/results/hyperparameter_tuning")

TARGET_COLUMNS = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]

# Drop these if they exist; ignore silently if not present
NON_FEATURE_COLUMNS = [
    "date",
    "sample_date",
    "station",
    "river",
    "site",
    "id",
]

# ======================================================
# Utilities
# ======================================================

def load_feature_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}")
    df = pd.read_csv(path)
    print(f"Loaded: {path}")
    print(f"Shape : {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    feature_cols = TARGET_PROFILES[target]["feature_set"]
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing profile features for {target}: {missing_cols}")
    return feature_cols


def get_search_spaces(random_state: int = 42):
    return {
        "RF_Tuned": (
            RandomForestRegressor(
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "n_estimators": [200, 300, 500, 800],
                "max_depth": [None, 8, 12, 16, 24],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", "log2", None],
            },
        ),

        "XGBoost_Tuned": (
            XGBRegressor(
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
                verbosity=0,
            ),
            {
                "n_estimators": [200, 400, 600, 800],
                "max_depth": [3, 4, 5, 6, 8],
                "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "min_child_weight": [1, 3, 5, 7],
                "gamma": [0.0, 0.1, 0.3, 0.5],
                "reg_alpha": [0.0, 0.1, 1.0],
                "reg_lambda": [1.0, 3.0, 5.0],
            },
        ),

        "LightGBM_Tuned": (
            LGBMRegressor(
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            {
                "n_estimators": [200, 400, 600, 800],
                "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
                "num_leaves": [15, 31, 63, 127],
                "max_depth": [-1, 6, 10, 16],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "min_child_samples": [10, 20, 30, 50],
                "reg_alpha": [0.0, 0.1, 1.0],
                "reg_lambda": [0.0, 0.1, 1.0, 3.0],
            },
        ),
    }


def tune_model(model, param_distributions, X_train, y_train):
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring="r2",
        cv=CV_TUNING,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


# ======================================================
# Main
# ======================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_feature_table(INPUT_FEATURE_TABLE)

    search_spaces = get_search_spaces(random_state=RANDOM_STATE)

    best_params_rows = []
    comparison_rows = []

    for target in TARGET_COLUMNS:
        print("\n" + "=" * 70)
        print(f"TUNING TARGET: {target}")
        print("=" * 70)

        feature_cols = get_feature_columns(df, target)
        print(f"Using {len(feature_cols)} target-profile features")
        print("Feature preview:", feature_cols[:15])

        df_target = df.dropna(subset=[target]).copy()

        X = df_target[feature_cols]
        y = df_target[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

        print(f"Train shape: {X_train.shape}")
        print(f"Test shape : {X_test.shape}")

        for model_name, (base_model, param_dist) in search_spaces.items():
            print("\n" + "-" * 60)
            print(f"Model : {model_name}")
            print(f"Target: {target}")
            print("-" * 60)

            search = tune_model(base_model, param_dist, X_train, y_train)
            best_model = search.best_estimator_

            print(f"Best Search CV R²: {search.best_score_:.4f}")
            print("Best Params:", search.best_params_)

            train_test_metrics = evaluate_train_test(
                best_model,
                X_train,
                y_train,
                X_test,
                y_test,
                verbose=True,
            )

            cv_metrics = cross_validate_model(
                best_model,
                X,
                y,
                cv=CV_EVAL,
                random_state=RANDOM_STATE,
                shuffle=True,
                verbose=True,
            )

            all_metrics = {}
            all_metrics.update(train_test_metrics)
            all_metrics.update(cv_metrics)
            all_metrics["Best_Search_R2"] = float(search.best_score_)

            comparison_rows.append(
                build_result_row(
                    parameter=target,
                    feature_set="target_profile",
                    model_name=model_name,
                    num_features=len(feature_cols),
                    metrics=all_metrics,
                )
            )

            best_params_rows.append(
                {
                    "Parameter": target,
                    "Model": model_name,
                    "Best_Search_R2": float(search.best_score_),
                    "Best_Params_JSON": json.dumps(search.best_params_),
                }
            )

    best_params_df = pd.DataFrame(best_params_rows)
    comparison_df = results_to_dataframe(comparison_rows)

    best_params_path = OUTPUT_DIR / "best_params_all_targets.csv"
    comparison_path = OUTPUT_DIR / "tuned_model_comparison.csv"

    best_params_df.to_csv(best_params_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)

    print("\n" + "=" * 70)
    print("Saved files:")
    print(f"- {best_params_path}")
    print(f"- {comparison_path}")
    print("=" * 70)

    print("\nTop models by target (sorted by CV_R2_Mean):")
    ranking = comparison_df.sort_values(
        ["Parameter", "CV_R2_Mean"],
        ascending=[True, False]
    )[
        ["Parameter", "Model", "CV_R2_Mean", "R2_Test", "RMSE_Test", "Generalization_Gap"]
    ]
    print(ranking.to_string(index=False))


if __name__ == "__main__":
    main()
