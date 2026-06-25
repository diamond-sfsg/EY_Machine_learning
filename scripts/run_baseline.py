import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.config import (
    TARGETS,
    STRICT_BASELINE_FEATURES,
    EXTENDED_BASELINE_FEATURES,
)
from src.preprocess import split_data
from src.evaluate import evaluate_model
from src.models import get_baseline_model, train_model


def run_pipeline(df: pd.DataFrame, target_col: str, feature_cols: list, model_name: str, random_state: int = 42):
    print(f"\n{'=' * 60}")
    print(f"Training Model for {target_col}")
    print(f"{'=' * 60}")

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=0.3, random_state=random_state
    )

    model = get_baseline_model(random_state=random_state)
    model = train_model(model, X_train, y_train)

    _, r2_train, rmse_train = evaluate_model(model, X_train, y_train, "Train")
    _, r2_test, rmse_test = evaluate_model(model, X_test, y_test, "Test")

    return {
        "Parameter": target_col,
        "Model": model_name,
        "Num_Features": len(feature_cols),
        "R2_Train": r2_train,
        "RMSE_Train": rmse_train,
        "R2_Test": r2_test,
        "RMSE_Test": rmse_test,
    }


def main():
    # 你当前直接用已经 engineer 好的数据表
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "df_fe.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed data file not found at: {data_path}\n"
            f"Please save your engineered dataset there or update the path in run_baseline.py."
        )

    df = pd.read_csv(data_path)

    baseline_sets = {
        "RF_StrictBaseline": STRICT_BASELINE_FEATURES,
        "RF_ExtendedBaseline": EXTENDED_BASELINE_FEATURES,
    }

    missing_targets = [col for col in TARGETS if col not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {missing_targets}")

    results = []

    for model_name, feature_cols in baseline_sets.items():
        missing_features = [col for col in feature_cols if col not in df.columns]
        if missing_features:
            raise ValueError(
                f"For model '{model_name}', missing feature columns: {missing_features}"
            )

        for target in TARGETS:
            result = run_pipeline(df, target, feature_cols, model_name=model_name)
            results.append(result)

    results_df = pd.DataFrame(results)

    print(f"\n{'=' * 60}")
    print("Baseline Summary")
    print(f"{'=' * 60}")
    print(results_df)

    output_dir = os.path.join(PROJECT_ROOT, "experiments", "results")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "baseline_results.csv")
    results_df.to_csv(output_path, index=False)

    print(f"\nSaved baseline results to: {output_path}")


if __name__ == "__main__":
    main()