import pandas as pd

from src.config import (
    CANDIDATE_FEATURES,
    FINAL_CORE_FEATURES,
    RAW_BASE_FEATURES,
    SPATIAL_CORE_FEATURES,
    TEMPORAL_FEATURES,
)


def _feature_group(feature: str) -> str:
    if feature in RAW_BASE_FEATURES:
        return "RAW_BASE_FEATURES"
    if feature in TEMPORAL_FEATURES:
        return "TEMPORAL_FEATURES"
    if feature in SPATIAL_CORE_FEATURES:
        return "SPATIAL_CORE_FEATURES"
    if feature in CANDIDATE_FEATURES:
        return "CANDIDATE_FEATURES"
    return "OTHER"


def _feature_role(feature: str) -> str:
    if feature in FINAL_CORE_FEATURES:
        return "core"
    if feature in CANDIDATE_FEATURES:
        return "candidate"
    return "metadata"


def build_feature_registry(generated_columns: list[str]) -> pd.DataFrame:
    """
    Build a flat registry of configured features and whether they were generated.
    """
    configured_features = list(
        dict.fromkeys(FINAL_CORE_FEATURES + CANDIDATE_FEATURES)
    )

    rows = []
    for feature in configured_features:
        rows.append(
            {
                "feature": feature,
                "group": _feature_group(feature),
                "role": _feature_role(feature),
                "generated": feature in generated_columns,
                "admission_required": feature in CANDIDATE_FEATURES,
            }
        )

    return pd.DataFrame(rows)
