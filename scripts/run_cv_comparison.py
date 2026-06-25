# Cross Validation
import sys
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.config import (  
    STRICT_BASELINE_FEATURES,
    EXTENDED_BASELINE_FEATURES,
)
from src.models import get_models  
from src.evaluate import cross_validate_model, build_result_row, results_to_dataframe  # noqa: E402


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
N_SPLITS = 5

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
    return X, y


def wrap_model_for_cv(model_name, model):
    """
    Use Pipeline so scaling happens correctly inside CV folds.
    """
    if model_name in LINEAR_MODELS:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", model),
        ])
    return model


def run_cv_comparison():
    df = load_feature_table()
    models = get_models(random_state=RANDOM_STATE)

    results = []

    print("=" * 80)
    print("CROSS VALIDATION COMPARISON")
    print("=" * 80)

    for feature_set_name, feature_cols in FEATURE_SETS.items():
        print(f"\nFeature Set: {feature_set_name} | Num Features: {len(feature_cols)}")
        print("-" * 80)

        for target_col in TARGET_COLUMNS:
            print(f"\nTarget: {target_col}")

            X, y = prepare_data(df, feature_cols, target_col)

            for model_name, model in models.items():
                model_for_cv = wrap_model_for_cv(model_name, model)

                metrics = cross_validate_model(
                    model=model_for_cv,
                    X=X,
                    y=y,
                    cv=N_SPLITS,
                    random_state=RANDOM_STATE,
                    shuffle=True,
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
                    f"CV_R2={metrics['CV_R2_Mean']:.4f} ± {metrics['CV_R2_Std']:.4f} | "
                    f"CV_RMSE={metrics['CV_RMSE_Mean']:.4f}"
                )

    results_df = results_to_dataframe(results)

    output_dir = PROJECT_ROOT / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cv_comparison_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 80)
    print("TOP CV RESULTS BY TARGET / FEATURE SET")
    print("=" * 80)

    summary_df = results_df.sort_values(
        by=["Parameter", "Feature_Set", "CV_R2_Mean"],
        ascending=[True, True, False],
    )
    print(summary_df)

    print(f"\nSaved CV results to: {output_path}")


if __name__ == "__main__":
    run_cv_comparison()