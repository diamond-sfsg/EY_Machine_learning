import os
import pandas as pd

from src.config import (
    CANDIDATE_FEATURES,
    FINAL_CORE_FEATURES,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def build_final_feature_table(
    top_n: int = 10,
    min_perm_targets: int = 2,
    min_builtin_count: int = 3,
):
    """
    Build final feature table:
    - always keep FINAL_CORE_FEATURES
    - select candidate features based on importance stability
    """

    importance_dir = os.path.join(
        PROJECT_ROOT,
        "experiments",
        "results",
        "feature_importance",
    )

    builtin_path = os.path.join(importance_dir, "all_targets_builtin_importance.csv")
    perm_path = os.path.join(importance_dir, "all_targets_permutation_importance.csv")

    if not os.path.exists(builtin_path):
        raise FileNotFoundError(f"Missing file: {builtin_path}")
    if not os.path.exists(perm_path):
        raise FileNotFoundError(f"Missing file: {perm_path}")

    builtin_df = pd.read_csv(builtin_path)
    perm_df = pd.read_csv(perm_path)

    # only look at candidate features for optional inclusion
    builtin_df = builtin_df[builtin_df["feature"].isin(CANDIDATE_FEATURES)].copy()
    perm_df = perm_df[perm_df["feature"].isin(CANDIDATE_FEATURES)].copy()

    # permutation rule: feature appears in top_n for at least min_perm_targets targets
    perm_top = perm_df[perm_df["rank"] <= top_n].copy()
    perm_counts = (
        perm_top.groupby("feature")["target"]
        .nunique()
        .reset_index(name="perm_target_count")
    )
    perm_selected = perm_counts[
        perm_counts["perm_target_count"] >= min_perm_targets
    ]["feature"].tolist()

    # builtin rule: feature appears in top_n at least min_builtin_count times
    builtin_top = builtin_df[builtin_df["rank"] <= top_n].copy()
    builtin_counts = (
        builtin_top.groupby("feature")
        .size()
        .reset_index(name="builtin_top_count")
    )
    builtin_selected = builtin_counts[
        builtin_counts["builtin_top_count"] >= min_builtin_count
    ]["feature"].tolist()

    selected_candidates = []
    for col in perm_selected + builtin_selected:
        if col not in selected_candidates:
            selected_candidates.append(col)

    final_features = FINAL_CORE_FEATURES + selected_candidates

    feature_table = pd.DataFrame({
        "feature": final_features,
        "feature_group": [
            "core" if col in FINAL_CORE_FEATURES else "candidate_selected"
            for col in final_features
        ],
        "selected_from_permutation": [
            col in perm_selected if col in CANDIDATE_FEATURES else False
            for col in final_features
        ],
        "selected_from_builtin": [
            col in builtin_selected if col in CANDIDATE_FEATURES else False
            for col in final_features
        ],
    })

    return final_features, feature_table


FINAL_FEATURE_TABLE, FINAL_FEATURE_TABLE_DF = build_final_feature_table()