from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.config import CANDIDATE_FEATURES, EXTENDED_BASELINE_FEATURES, TARGETS
from src.models import get_baseline_model

N_SPLITS = 3
SCREEN_RF_ESTIMATORS = 40


def _safe_group_kfold(groups: pd.Series, n_splits: int):
    groups = pd.Series(groups).astype(str)
    n_groups = groups.nunique()
    if n_groups < 2:
        return None, None
    return GroupKFold(n_splits=min(n_splits, n_groups)), groups


def _spatial_groups(df: pd.DataFrame) -> pd.Series:
    if "geo_cluster" in df.columns and df["geo_cluster"].nunique() >= 2:
        return df["geo_cluster"].astype(str)

    lat_bins = pd.qcut(df["Latitude"], q=5, labels=False, duplicates="drop")
    lon_bins = pd.qcut(df["Longitude"], q=5, labels=False, duplicates="drop")
    return lat_bins.astype(str) + "_" + lon_bins.astype(str)


def _temporal_groups(df: pd.DataFrame) -> pd.Series:
    for col in ["year", "month", "season"]:
        if col in df.columns and df[col].nunique() >= 2:
            return df[col].astype(str)
    return pd.Series(["all"] * len(df), index=df.index)


def build_cv_specs(df: pd.DataFrame, n_splits: int = 5, random_state: int = 42):
    specs = [
        {
            "cv_strategy": "random_kfold",
            "splitter": KFold(n_splits=n_splits, shuffle=True, random_state=random_state),
            "groups": None,
        }
    ]

    spatial_splitter, spatial_groups = _safe_group_kfold(_spatial_groups(df), n_splits)
    if spatial_splitter is not None:
        specs.append(
            {
                "cv_strategy": "spatial_group_kfold",
                "splitter": spatial_splitter,
                "groups": spatial_groups,
            }
        )

    temporal_splitter, temporal_groups = _safe_group_kfold(_temporal_groups(df), n_splits)
    if temporal_splitter is not None:
        specs.append(
            {
                "cv_strategy": "temporal_group_kfold",
                "splitter": temporal_splitter,
                "groups": temporal_groups,
            }
        )

    return specs


def cv_r2_score(
    X: pd.DataFrame,
    y: pd.Series,
    splitter,
    groups=None,
    random_state: int = 42,
):
    fold_scores = []

    for train_idx, valid_idx in splitter.split(X, y, groups):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        model = get_baseline_model(random_state=random_state)
        model.set_params(n_estimators=SCREEN_RF_ESTIMATORS)
        model.fit(X_train, y_train)

        preds = model.predict(X_valid)
        fold_scores.append(r2_score(y_valid, preds))

    fold_scores = np.array(fold_scores, dtype=float)
    return {
        "cv_r2_mean": float(fold_scores.mean()),
        "cv_r2_std": float(fold_scores.std()),
        "fold_scores": fold_scores.tolist(),
    }


def evaluate_feature_set(
    df: pd.DataFrame,
    feature_cols: list[str],
    targets: list[str],
    cv_specs: list[dict],
    random_state: int = 42,
    set_name: str = "baseline",
):
    results = []

    for target in targets:
        data = df[feature_cols + [target]].dropna().copy()
        X = data[feature_cols]
        y = data[target]

        for spec in cv_specs:
            groups = spec["groups"]
            aligned_groups = groups.loc[data.index] if groups is not None else None
            metrics = cv_r2_score(
                X=X,
                y=y,
                splitter=spec["splitter"],
                groups=aligned_groups,
                random_state=random_state,
            )

            results.append(
                {
                    "set_name": set_name,
                    "target": target,
                    "cv_strategy": spec["cv_strategy"],
                    "n_features": len(feature_cols),
                    "cv_r2_mean": metrics["cv_r2_mean"],
                    "cv_r2_std": metrics["cv_r2_std"],
                    "fold_scores": str(metrics["fold_scores"]),
                }
            )

    return pd.DataFrame(results)


def make_target_decision(
    mean_delta: float,
    min_delta: float,
    improved_strategies: int,
    total_strategies: int,
) -> str:
    if mean_delta >= 0.001 and min_delta >= -0.003 and improved_strategies >= 2:
        return "accept"
    if mean_delta > 0 and improved_strategies >= max(1, total_strategies // 2):
        return "watch"
    return "reject"


def make_global_decision(group: pd.DataFrame) -> str:
    target_decisions = group["target_decision"].value_counts().to_dict()
    if target_decisions.get("accept", 0) >= 1:
        return "accept_for_some_targets"
    if target_decisions.get("watch", 0) >= 1:
        return "watch"
    return "reject"


def save_csv_with_fallback(df: pd.DataFrame, path: str) -> str:
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        root, ext = os.path.splitext(path)
        fallback_path = f"{root}_latest{ext}"
        df.to_csv(fallback_path, index=False)
        print(f"[WARN] Could not write locked file: {path}")
        print(f"[WARN] Wrote fallback: {fallback_path}")
        return fallback_path


def main():
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "df_fe.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed data file not found at: {data_path}\n"
            f"Run scripts/build_feature_table.py first."
        )

    df = pd.read_csv(data_path)

    missing_targets = [col for col in TARGETS if col not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {missing_targets}")

    required_features = EXTENDED_BASELINE_FEATURES + CANDIDATE_FEATURES
    missing_features = [col for col in required_features if col not in df.columns]
    if missing_features:
        raise ValueError(
            f"Missing feature columns: {missing_features}\n"
            f"Run scripts/build_feature_table.py to generate candidate features."
        )

    cv_specs = build_cv_specs(df, n_splits=N_SPLITS, random_state=42)
    print("CV strategies:", [spec["cv_strategy"] for spec in cv_specs])

    print("\n" + "=" * 70)
    print("Running baseline multi-CV evaluation")
    print("=" * 70)

    baseline_df = evaluate_feature_set(
        df=df,
        feature_cols=EXTENDED_BASELINE_FEATURES,
        targets=TARGETS,
        cv_specs=cv_specs,
        random_state=42,
        set_name="baseline",
    )

    print(baseline_df[["target", "cv_strategy", "n_features", "cv_r2_mean", "cv_r2_std"]])

    baseline_map = {
        (row["target"], row["cv_strategy"]): row["cv_r2_mean"]
        for _, row in baseline_df.iterrows()
    }

    detailed_rows = []

    print("\n" + "=" * 70)
    print("Running candidate feature multi-CV admission")
    print("=" * 70)

    for feature in CANDIDATE_FEATURES:
        trial_features = EXTENDED_BASELINE_FEATURES + [feature]
        trial_df = evaluate_feature_set(
            df=df,
            feature_cols=trial_features,
            targets=TARGETS,
            cv_specs=cv_specs,
            random_state=42,
            set_name=f"baseline+{feature}",
        )

        for _, row in trial_df.iterrows():
            key = (row["target"], row["cv_strategy"])
            baseline_score = baseline_map[key]
            delta = row["cv_r2_mean"] - baseline_score

            detailed_rows.append(
                {
                    "feature": feature,
                    "target": row["target"],
                    "cv_strategy": row["cv_strategy"],
                    "baseline_cv_r2": baseline_score,
                    "trial_cv_r2": row["cv_r2_mean"],
                    "trial_cv_std": row["cv_r2_std"],
                    "delta_vs_baseline": delta,
                    "n_features": row["n_features"],
                    "fold_scores": row["fold_scores"],
                }
            )

    detailed_results_df = pd.DataFrame(detailed_rows)
    total_strategies = detailed_results_df["cv_strategy"].nunique()

    summary_rows = []
    for (feature, target), group in detailed_results_df.groupby(["feature", "target"]):
        mean_delta = float(group["delta_vs_baseline"].mean())
        min_delta = float(group["delta_vs_baseline"].min())
        improved_strategies = int((group["delta_vs_baseline"] > 0).sum())
        decision = make_target_decision(
            mean_delta=mean_delta,
            min_delta=min_delta,
            improved_strategies=improved_strategies,
            total_strategies=total_strategies,
        )

        summary_rows.append(
            {
                "feature": feature,
                "target": target,
                "mean_delta": mean_delta,
                "min_delta": min_delta,
                "improved_strategies": improved_strategies,
                "evaluated_strategies": int(group["cv_strategy"].nunique()),
                "target_decision": decision,
            }
        )

    summary_by_target_df = pd.DataFrame(summary_rows)
    decision_order = {"accept": 0, "watch": 1, "reject": 2}
    summary_by_target_df["decision_rank"] = summary_by_target_df["target_decision"].map(decision_order)
    summary_by_target_df = summary_by_target_df.sort_values(
        by=["target", "decision_rank", "mean_delta"],
        ascending=[True, True, False],
    ).drop(columns=["decision_rank"])

    global_rows = []
    for feature, group in summary_by_target_df.groupby("feature"):
        global_rows.append(
            {
                "feature": feature,
                "mean_delta": float(group["mean_delta"].mean()),
                "min_delta": float(group["min_delta"].min()),
                "accepted_targets": int((group["target_decision"] == "accept").sum()),
                "watched_targets": int((group["target_decision"] == "watch").sum()),
                "global_decision": make_global_decision(group),
            }
        )
    summary_df = pd.DataFrame(global_rows).sort_values(
        by=["global_decision", "mean_delta"],
        ascending=[True, False],
    )

    output_dir = os.path.join(PROJECT_ROOT, "experiments", "results")
    os.makedirs(output_dir, exist_ok=True)

    baseline_out = os.path.join(output_dir, "feature_screen_baseline_cv.csv")
    detailed_out = os.path.join(output_dir, "feature_screen_detailed.csv")
    summary_target_out = os.path.join(output_dir, "feature_screen_by_target.csv")
    summary_out = os.path.join(output_dir, "feature_screen_summary.csv")

    baseline_out = save_csv_with_fallback(baseline_df, baseline_out)
    detailed_out = save_csv_with_fallback(detailed_results_df, detailed_out)
    summary_target_out = save_csv_with_fallback(summary_by_target_df, summary_target_out)
    summary_out = save_csv_with_fallback(summary_df, summary_out)

    print("\n" + "=" * 70)
    print("Feature Admission By Target")
    print("=" * 70)
    print(summary_by_target_df)

    print("\n" + "=" * 70)
    print("Feature Admission Summary")
    print("=" * 70)
    print(summary_df)

    print("\nSaved files:")
    print(f"- {baseline_out}")
    print(f"- {detailed_out}")
    print(f"- {summary_target_out}")
    print(f"- {summary_out}")


if __name__ == "__main__":
    main()
