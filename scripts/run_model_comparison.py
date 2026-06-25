#普通 train/test split 对比

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    STRICT_BASELINE_FEATURES,
    EXTENDED_BASELINE_FEATURES,
)
from src.models import get_models, train_model  # noqa: E402
from src.evaluate import evaluate_train_test, build_result_row, results_to_dataframe  # noqa: E402


TARGET_COLUMNS = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]

FEATURE_SETS = {
    "StrictBaseline": STRICT_BASELINE_FEATURES,
    "ExtendedBaseline": EXTENDED_BASELINE_FEATURES,
}

RANDOM_STATE = 42
TEST_SIZE = 0.3

LINEAR_MODELS = {"Linear_Ridge"}


def load_feature_table() -> pd.DataFrame:
    data_path = PROJECT_ROOT / "data" / "processed" / "df_fe.csv"
    return pd.read_csv(data_path)


def prepare_data(df, feature_cols, target_col):
    needed_cols = feature_cols + [target_col]
    missing_cols = [c for c in needed_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns for {target_col}: {missing_cols}")

    data = df[needed_cols].dropna().copy()

    X = data[feature_cols]
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    return X_train, X_test, y_train, y_test


def maybe_scale_data(model_name, X_train, X_test):
    """
    Scale only linear models.
    """
    if model_name in LINEAR_MODELS:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled

    return X_train, X_test


def run_model_comparison():
    df = load_feature_table()
    models = get_models(random_state=RANDOM_STATE)

    results = []

    print("=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    for feature_set_name, feature_cols in FEATURE_SETS.items():
        print(f"\nFeature Set: {feature_set_name} | Num Features: {len(feature_cols)}")
        print("-" * 80)

        for target_col in TARGET_COLUMNS:
            print(f"\nTarget: {target_col}")

            X_train, X_test, y_train, y_test = prepare_data(df, feature_cols, target_col)

            for model_name, model in models.items():
                X_train_input, X_test_input = maybe_scale_data(model_name, X_train, X_test)

                trained_model = train_model(model, X_train_input, y_train)

                metrics = evaluate_train_test(
                    model=trained_model,
                    X_train=X_train_input,
                    y_train=y_train,
                    X_test=X_test_input,
                    y_test=y_test,
                    verbose=False,
                )

                row = build_result_row(
                    parameter=target_col,
                    feature_set=feature_set_name,
                    model_name=model_name,
                    num_features=len(feature_cols),
                    metrics=metrics,
                )
                results.append(row)

                print(
                    f"{model_name:<15} | "
                    f"R2_Test={metrics['R2_Test']:.4f} | "
                    f"RMSE_Test={metrics['RMSE_Test']:.4f} | "
                    f"Gap={metrics['Generalization_Gap']:.4f}"
                )

    results_df = results_to_dataframe(results)

    output_dir = PROJECT_ROOT / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "model_comparison_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 80)
    print("TOP RESULTS BY TARGET / FEATURE SET")
    print("=" * 80)

    summary_df = results_df.sort_values(
        by=["Parameter", "Feature_Set", "R2_Test"],
        ascending=[True, True, False],
    )
    print(summary_df)

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    run_model_comparison()