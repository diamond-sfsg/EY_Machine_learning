import os
import sys
import warnings

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.config import TARGETS, ALL_FEATURES_FOR_SELECTION
from src.models import get_models, train_model


def plot_top_features(
    importance_df: pd.DataFrame,
    target_name: str,
    model_name: str,
    output_path: str,
    top_n: int = 15,
    importance_col: str = "importance",
):
    """
    Save a horizontal bar chart of the top-N feature importances.
    """
    top_df = importance_df.sort_values(importance_col, ascending=False).head(top_n).copy()
    top_df = top_df.iloc[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(top_df["feature"], top_df[importance_col])
    plt.xlabel(importance_col.replace("_", " ").title())
    plt.ylabel("Feature")
    plt.title(f"Top {top_n} Features - {target_name} ({model_name})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def get_builtin_importance(model, feature_cols: list, model_name: str) -> pd.DataFrame:
    """
    Extract built-in feature importance for tree-based models only.
    """
    if not hasattr(model, "feature_importances_"):
        return None

    importance_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importance_df["rank"] = range(1, len(importance_df) + 1)
    importance_df["model"] = model_name
    importance_df["importance_type"] = "builtin"

    return importance_df


def get_permutation_importance(model, X_valid, y_valid, model_name: str, random_state: int = 42) -> pd.DataFrame:
    """
    Compute permutation importance on validation split.
    Works for all fitted sklearn-compatible models.
    """
    result = permutation_importance(
        estimator=model,
        X=X_valid,
        y=y_valid,
        n_repeats=10,
        random_state=random_state,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": X_valid.columns,
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance", ascending=False)

    importance_df["rank"] = range(1, len(importance_df) + 1)
    importance_df["model"] = model_name
    importance_df["importance_type"] = "permutation"

    return importance_df


def compute_feature_importance(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list,
    random_state: int = 42,
):
    """
    Train all models for one target and return:
    - built-in feature importances for tree models
    - permutation importances for all models
    """
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    models = get_models(random_state=random_state)

    builtin_results = []
    permutation_results = []

    for model_name, model in models.items():
        print(f"  Training {model_name}...")
        fitted_model = train_model(model, X_train, y_train)

        # Built-in importance (tree models only)
        builtin_df = get_builtin_importance(
            model=fitted_model,
            feature_cols=feature_cols,
            model_name=model_name,
        )
        if builtin_df is not None:
            builtin_df["target"] = target_col
            builtin_results.append(builtin_df)

        # Permutation importance (all models)
        perm_df = get_permutation_importance(
            model=fitted_model,
            X_valid=X_valid,
            y_valid=y_valid,
            model_name=model_name,
            random_state=random_state,
        )
        perm_df["target"] = target_col
        permutation_results.append(perm_df)

    builtin_results_df = pd.concat(builtin_results, ignore_index=True) if builtin_results else pd.DataFrame()
    permutation_results_df = pd.concat(permutation_results, ignore_index=True)

    return builtin_results_df, permutation_results_df


def build_stability_summary(builtin_df: pd.DataFrame, permutation_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine all importance outputs and summarize feature stability.
    """
    frames = []
    if not builtin_df.empty:
        frames.append(builtin_df)
    if not permutation_df.empty:
        frames.append(permutation_df)

    combined = pd.concat(frames, ignore_index=True)

    summary = (
        combined.groupby(["target", "feature"], as_index=False)
        .agg(
            mean_importance=("importance", "mean"),
            std_importance=("importance", "std"),
            mean_rank=("rank", "mean"),
            best_rank=("rank", "min"),
            appearances=("rank", "count"),
        )
        .sort_values(["target", "mean_rank", "mean_importance"], ascending=[True, True, False])
    )

    summary["stability_rank"] = summary.groupby("target").cumcount() + 1
    return summary


def main():
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "df_fe.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed data file not found at: {data_path}\n"
            f"Please save your engineered dataset there first."
        )

    df = pd.read_csv(data_path)

    missing_targets = [col for col in TARGETS if col not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {missing_targets}")

    missing_features = [col for col in ALL_FEATURES_FOR_SELECTION if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    output_dir = os.path.join(PROJECT_ROOT, "experiments", "results", "feature_importance")
    os.makedirs(output_dir, exist_ok=True)

    all_builtin = []
    all_permutation = []

    print("\n" + "=" * 70)
    print("Running feature importance analysis")
    print("=" * 70)

    for target in TARGETS:
        print(f"\nProcessing target: {target}")

        builtin_df, permutation_df = compute_feature_importance(
            df=df,
            target_col=target,
            feature_cols=ALL_FEATURES_FOR_SELECTION,
            random_state=42,
        )

        if not builtin_df.empty:
            all_builtin.append(builtin_df)
        all_permutation.append(permutation_df)

        safe_target = target.lower().replace(" ", "_")

        # Save built-in importance by model
        if not builtin_df.empty:
            for model_name in builtin_df["model"].unique():
                model_df = builtin_df[builtin_df["model"] == model_name].copy()
                model_df = model_df.sort_values("importance", ascending=False).reset_index(drop=True)
                model_df["rank"] = range(1, len(model_df) + 1)

                csv_path = os.path.join(output_dir, f"{safe_target}_{model_name.lower()}_builtin_importance.csv")
                png_path = os.path.join(output_dir, f"{safe_target}_{model_name.lower()}_builtin_importance.png")

                model_df.to_csv(csv_path, index=False)
                plot_top_features(
                    importance_df=model_df,
                    target_name=target,
                    model_name=model_name,
                    output_path=png_path,
                    top_n=15,
                    importance_col="importance",
                )

                print(f"Saved CSV: {csv_path}")
                print(f"Saved plot: {png_path}")
                print(model_df[["rank", "feature", "importance"]].head(10))

        # Save permutation importance by model
        for model_name in permutation_df["model"].unique():
            model_df = permutation_df[permutation_df["model"] == model_name].copy()
            model_df = model_df.sort_values("importance", ascending=False).reset_index(drop=True)
            model_df["rank"] = range(1, len(model_df) + 1)

            csv_path = os.path.join(output_dir, f"{safe_target}_{model_name.lower()}_permutation_importance.csv")
            png_path = os.path.join(output_dir, f"{safe_target}_{model_name.lower()}_permutation_importance.png")

            model_df.to_csv(csv_path, index=False)
            plot_top_features(
                importance_df=model_df,
                target_name=target,
                model_name=f"{model_name} Permutation",
                output_path=png_path,
                top_n=15,
                importance_col="importance",
            )

            print(f"Saved CSV: {csv_path}")
            print(f"Saved plot: {png_path}")
            print(model_df[["rank", "feature", "importance", "importance_std"]].head(10))

    # Save combined results
    all_builtin_df = pd.concat(all_builtin, ignore_index=True) if all_builtin else pd.DataFrame()
    all_permutation_df = pd.concat(all_permutation, ignore_index=True)

    if not all_builtin_df.empty:
        all_builtin_path = os.path.join(output_dir, "all_targets_builtin_importance.csv")
        all_builtin_df.to_csv(all_builtin_path, index=False)
    else:
        all_builtin_path = None

    all_permutation_path = os.path.join(output_dir, "all_targets_permutation_importance.csv")
    all_permutation_df.to_csv(all_permutation_path, index=False)

    stability_df = build_stability_summary(
        builtin_df=all_builtin_df,
        permutation_df=all_permutation_df,
    )
    stability_path = os.path.join(output_dir, "feature_importance_stability_summary.csv")
    stability_df.to_csv(stability_path, index=False)

    print("\n" + "=" * 70)
    print("Feature Importance Stability Summary")
    print("=" * 70)

    for target in TARGETS:
        print(f"\nTop stable features for {target}:")
        print(
            stability_df[stability_df["target"] == target][
                ["stability_rank", "feature", "mean_importance", "mean_rank", "appearances"]
            ].head(15)
        )

    print("\nSaved files:")
    if all_builtin_path:
        print(f"- {all_builtin_path}")
    print(f"- {all_permutation_path}")
    print(f"- {stability_path}")


if __name__ == "__main__":
    main()
