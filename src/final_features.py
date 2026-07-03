from __future__ import annotations

from __future__ import annotations

import os
from collections import defaultdict

import pandas as pd

from src.config import CANDIDATE_FEATURES, FINAL_CORE_FEATURES, TARGETS

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
IMPORTANCE_DIR = os.path.join(RESULTS_DIR, "feature_importance")


def _read_csv_if_exists(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def _unique(values) -> list:
    return list(dict.fromkeys(values))


def _candidate_importance_flags(
    top_n: int = 10,
    min_perm_targets: int = 1,
    min_builtin_count: int = 2,
) -> dict[str, dict[str, set[str]]]:
    flags = defaultdict(lambda: {"permutation": set(), "builtin": set()})

    builtin_df = _read_csv_if_exists(
        os.path.join(IMPORTANCE_DIR, "all_targets_builtin_importance.csv")
    )
    perm_df = _read_csv_if_exists(
        os.path.join(IMPORTANCE_DIR, "all_targets_permutation_importance.csv")
    )

    if not perm_df.empty:
        perm_df = perm_df[perm_df["feature"].isin(CANDIDATE_FEATURES)].copy()
        perm_top = perm_df[perm_df["rank"] <= top_n]
        perm_counts = (
            perm_top.groupby(["target", "feature"])
            .size()
            .reset_index(name="top_count")
        )
        for _, row in perm_counts.iterrows():
            if row["top_count"] >= min_perm_targets:
                flags[row["target"]]["permutation"].add(row["feature"])

    if not builtin_df.empty:
        builtin_df = builtin_df[builtin_df["feature"].isin(CANDIDATE_FEATURES)].copy()
        builtin_top = builtin_df[builtin_df["rank"] <= top_n]
        builtin_counts = (
            builtin_top.groupby(["target", "feature"])
            .size()
            .reset_index(name="top_count")
        )
        for _, row in builtin_counts.iterrows():
            if row["top_count"] >= min_builtin_count:
                flags[row["target"]]["builtin"].add(row["feature"])

    return flags


def _candidate_admission_flags() -> dict[str, dict[str, str]]:
    path = os.path.join(RESULTS_DIR, "feature_screen_by_target.csv")
    admission_df = _read_csv_if_exists(path)
    if admission_df.empty:
        return {}

    accepted = {}
    for _, row in admission_df.iterrows():
        accepted.setdefault(row["target"], {})[row["feature"]] = row["target_decision"]
    return accepted


def build_target_feature_tables(
    top_n: int = 10,
    min_perm_targets: int = 1,
    min_builtin_count: int = 2,
):
    """
    Build target-specific final feature sets.

    Candidate features are admitted per target when multi-CV screening accepts
    them. Importance stability can also include a candidate for a target when
    screening output is unavailable or marks it as watch.
    """
    importance_flags = _candidate_importance_flags(
        top_n=top_n,
        min_perm_targets=min_perm_targets,
        min_builtin_count=min_builtin_count,
    )
    admission_flags = _candidate_admission_flags()

    feature_sets = {}
    rows = []

    for target in TARGETS:
        target_admission = admission_flags.get(target, {})
        target_importance = importance_flags.get(target, {"permutation": set(), "builtin": set()})

        accepted_from_admission = [
            feature
            for feature, decision in target_admission.items()
            if decision == "accept"
        ]
        watched_with_importance = [
            feature
            for feature, decision in target_admission.items()
            if decision == "watch"
            and (
                feature in target_importance["permutation"]
                or feature in target_importance["builtin"]
            )
        ]

        if target_admission:
            selected_candidates = _unique(accepted_from_admission + watched_with_importance)
        else:
            selected_candidates = _unique(
                list(target_importance["permutation"]) + list(target_importance["builtin"])
            )

        feature_sets[target] = _unique(FINAL_CORE_FEATURES + selected_candidates)

        for feature in feature_sets[target]:
            is_candidate = feature in CANDIDATE_FEATURES
            rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "feature_group": "candidate_selected" if is_candidate else "core",
                    "selected_from_admission": target_admission.get(feature) == "accept",
                    "admission_decision": target_admission.get(feature, ""),
                    "selected_from_permutation": feature in target_importance["permutation"],
                    "selected_from_builtin": feature in target_importance["builtin"],
                }
            )

    return feature_sets, pd.DataFrame(rows)


def build_final_feature_table(**kwargs):
    """
    Backward-compatible global feature table.
    """
    target_feature_sets, target_table = build_target_feature_tables(**kwargs)
    global_features = _unique(
        feature
        for target in TARGETS
        for feature in target_feature_sets[target]
    )

    rows = []
    for feature in global_features:
        matching = target_table[target_table["feature"] == feature]
        is_candidate = feature in CANDIDATE_FEATURES
        rows.append(
            {
                "feature": feature,
                "feature_group": "candidate_selected" if is_candidate else "core",
                "selected_from_permutation": bool(matching["selected_from_permutation"].any()),
                "selected_from_builtin": bool(matching["selected_from_builtin"].any()),
            }
        )

    return global_features, pd.DataFrame(rows)


TARGET_FEATURE_SETS, TARGET_FEATURE_TABLE_DF = build_target_feature_tables()
FINAL_FEATURE_TABLE, FINAL_FEATURE_TABLE_DF = build_final_feature_table()
