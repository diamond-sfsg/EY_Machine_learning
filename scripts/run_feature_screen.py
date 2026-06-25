import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.config import (
    TARGETS,
    EXTENDED_BASELINE_FEATURES,
    CANDIDATE_FEATURES,
)
from src.models import get_baseline_model


def cv_r2_score(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, random_state: int = 42):
    """
    Run K-Fold CV and return mean/std R² and per-fold scores.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_scores = []

    for train_idx, valid_idx in kf.split(X):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        model = get_baseline_model(random_state=random_state)
        model.fit(X_train, y_train)

        preds = model.predict(X_valid)
        score = r2_score(y_valid, preds)
        fold_scores.append(score)

    fold_scores = np.array(fold_scores)

    return {
        "cv_r2_mean": fold_scores.mean(),
        "cv_r2_std": fold_scores.std(),
        "fold_scores": fold_scores.tolist(),
    }


def evaluate_feature_set(
    df: pd.DataFrame,
    feature_cols: list,
    targets: list,
    n_splits: int = 5,
    random_state: int = 42,
    set_name: str = "baseline",
):
    """
    Evaluate one feature set across all targets.
    """
    results = []

    for target in targets:
        X = df[feature_cols].copy()
        y = df[target].copy()

        metrics = cv_r2_score(
            X=X,
            y=y,
            n_splits=n_splits,
            random_state=random_state,
        )

        results.append(
            {
                "set_name": set_name,
                "target": target,
                "n_features": len(feature_cols),
                "cv_r2_mean": metrics["cv_r2_mean"],
                "cv_r2_std": metrics["cv_r2_std"],
                "fold_scores": str(metrics["fold_scores"]),
            }
        )

    return pd.DataFrame(results)


def make_decision(mean_delta: float, min_delta: float, improved_targets: int) -> str:
    """
    Decision rule for feature acceptance.
    """
    if mean_delta >= 0.003 and min_delta >= -0.002 and improved_targets >= 2:
        return "accept"
    elif mean_delta > 0:
        return "watch"
    else:
        return "reject"


def main():
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "df_fe.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed data file not found at: {data_path}\n"
            f"Please save your engineered dataset there first."
        )

    df = pd.read_csv(data_path)

    # Check required columns
    missing_targets = [col for col in TARGETS if col not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {missing_targets}")

    missing_baseline = [col for col in EXTENDED_BASELINE_FEATURES if col not in df.columns]
    if missing_baseline:
        raise ValueError(f"Missing baseline feature columns: {missing_baseline}")

    # 1) Evaluate baseline
    print("\n" + "=" * 70)
    print("Running baseline CV evaluation")
    print("=" * 70)

    baseline_df = evaluate_feature_set(
        df=df,
        feature_cols=EXTENDED_BASELINE_FEATURES,
        targets=TARGETS,
        n_splits=5,
        random_state=42,
        set_name="baseline",
    )

    print("\nBaseline CV Results:")
    print(baseline_df[["target", "n_features", "cv_r2_mean", "cv_r2_std"]])

    baseline_map = {
        row["target"]: row["cv_r2_mean"]
        for _, row in baseline_df.iterrows()
    }

    # 2) Evaluate baseline + one candidate feature
    detailed_rows = []

    print("\n" + "=" * 70)
    print("Running candidate feature screening")
    print("=" * 70)

    for feature in CANDIDATE_FEATURES:
        if feature not in df.columns:
            print(f"[SKIP] Missing candidate feature: {feature}")
            continue

        trial_features = EXTENDED_BASELINE_FEATURES + [feature]

        trial_df = evaluate_feature_set(
            df=df,
            feature_cols=trial_features,
            targets=TARGETS,
            n_splits=5,
            random_state=42,
            set_name=f"baseline+{feature}",
        )

        for _, row in trial_df.iterrows():
            target = row["target"]
            baseline_score = baseline_map[target]
            delta = row["cv_r2_mean"] - baseline_score

            detailed_rows.append(
                {
                    "feature": feature,
                    "target": target,
                    "baseline_cv_r2": baseline_score,
                    "trial_cv_r2": row["cv_r2_mean"],
                    "trial_cv_std": row["cv_r2_std"],
                    "delta_vs_baseline": delta,
                    "n_features": row["n_features"],
                    "fold_scores": row["fold_scores"],
                }
            )

    detailed_results_df = pd.DataFrame(detailed_rows)

    if detailed_results_df.empty:
        print("\nNo candidate features were evaluated.")
        return

    # 3) Summarize feature-level decisions
    summary_rows = []

    for feature, group in detailed_results_df.groupby("feature"):
        mean_delta = group["delta_vs_baseline"].mean()
        min_delta = group["delta_vs_baseline"].min()
        improved_targets = int((group["delta_vs_baseline"] > 0).sum())
        decision = make_decision(mean_delta, min_delta, improved_targets)

        summary_rows.append(
            {
                "feature": feature,
                "mean_delta": mean_delta,
                "min_delta": min_delta,
                "improved_targets": improved_targets,
                "decision": decision,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["decision", "mean_delta"],
        ascending=[True, False]
    )

    # Better decision ordering
    decision_order = {"accept": 0, "watch": 1, "reject": 2}
    summary_df["decision_rank"] = summary_df["decision"].map(decision_order)
    summary_df = summary_df.sort_values(
        by=["decision_rank", "mean_delta"],
        ascending=[True, False]
    ).drop(columns=["decision_rank"])

    # 4) Save outputs
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "results")
    os.makedirs(output_dir, exist_ok=True)

    baseline_out = os.path.join(output_dir, "feature_screen_baseline_cv.csv")
    detailed_out = os.path.join(output_dir, "feature_screen_detailed.csv")
    summary_out = os.path.join(output_dir, "feature_screen_summary.csv")

    baseline_df.to_csv(baseline_out, index=False)
    detailed_results_df.to_csv(detailed_out, index=False)
    summary_df.to_csv(summary_out, index=False)

    # 5) Print results
    print("\n" + "=" * 70)
    print("Feature Screening Detailed Results")
    print("=" * 70)
    print(
        detailed_results_df[
            [
                "feature",
                "target",
                "baseline_cv_r2",
                "trial_cv_r2",
                "delta_vs_baseline",
                "trial_cv_std",
            ]
        ]
    )

    print("\n" + "=" * 70)
    print("Feature Screening Summary")
    print("=" * 70)
    print(summary_df)

    print("\nSaved files:")
    print(f"- {baseline_out}")
    print(f"- {detailed_out}")
    print(f"- {summary_out}")


if __name__ == "__main__":
    main()