import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# Make project root importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.data_loader import load_raw_data
from src.features import (
    build_feature_table,
    add_interaction_features,
)
from src.config import (
    TARGETS,
    RAW_BASE_FEATURES,
    TEMPORAL_FEATURES,
    SPATIAL_CORE_FEATURES,
    CANDIDATE_FEATURES,
)


def validate_required_columns(df: pd.DataFrame, required_cols: list, dataset_name: str = "dataset"):
    """
    Validate that all required columns exist in the dataframe.
    """
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {dataset_name}: {missing}")


def print_dataset_summary(df: pd.DataFrame, name: str):
    """
    Print basic dataset summary.
    """
    print("\n" + "=" * 70)
    print(f"{name} Summary")
    print("=" * 70)
    print(f"Shape: {df.shape}")
    print(f"Columns ({len(df.columns)}):")
    print(df.columns.tolist())


def main():
    # -----------------------------
    # Paths
    # -----------------------------
    raw_path = os.path.join(PROJECT_ROOT, "data", "raw", "cleaned_data.csv")
    interim_path = os.path.join(PROJECT_ROOT, "data", "interim", "origin_feature.csv")
    processed_path = os.path.join(PROJECT_ROOT, "data", "processed", "df_fe.csv")
    registry_path = os.path.join(PROJECT_ROOT, "experiments", "results", "feature_table_registry.csv")

    # -----------------------------
    # Check raw file
    # -----------------------------
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Raw data file not found at: {raw_path}\n"
            f"Please save cleaned_data.csv under data/raw/ first."
        )

    # -----------------------------
    # Load raw data
    # -----------------------------
    df_raw = load_raw_data(raw_path, parse_dates=["Sample Date"])

    print_dataset_summary(df_raw, "Raw Data")

    # -----------------------------
    # Validate raw structure
    # -----------------------------
    required_raw_cols = [
        "Latitude",
        "Longitude",
        "Sample Date",
        "nir",
        "green",
        "swir16",
        "swir22",
        "NDMI",
        "MNDWI",
        "pet",
    ] + TARGETS

    validate_required_columns(df_raw, required_raw_cols, dataset_name="raw data")

    # -----------------------------
    # Build main feature table
    # -----------------------------
    # Default strategy:
    # - include temporal features
    # - include spatial core features
    # - DO NOT include interaction features in baseline main table
    #   because your feature screening showed they do not help baseline.
    df_fe = build_feature_table(
        df=df_raw,
        include_temporal=True,
        include_spatial_core=True,
        include_interactions=False,
        clean_output=True,
        date_col="Sample Date",
    )

    # -----------------------------
    # Optional: build candidate-only columns for reference
    # -----------------------------
    # If you want origin_feature.csv to also contain candidate interaction features,
    # uncomment the next line. For now, we keep processed baseline clean.
    # df_fe = add_interaction_features(df_fe)

    # -----------------------------
    # Validate processed structure
    # -----------------------------
    expected_processed_cols = (
        TARGETS
        + RAW_BASE_FEATURES
        + TEMPORAL_FEATURES
        + SPATIAL_CORE_FEATURES
    )

    validate_required_columns(df_fe, expected_processed_cols, dataset_name="feature table")

    # -----------------------------
    # Make output directories
    # -----------------------------
    os.makedirs(os.path.dirname(interim_path), exist_ok=True)
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)

    # -----------------------------
    # Save outputs
    # -----------------------------
    df_fe.to_csv(interim_path, index=False, encoding="utf-8")
    df_fe.to_csv(processed_path, index=False, encoding="utf-8")

    # -----------------------------
    # Save feature registry table
    # -----------------------------
    registry_rows = []

    for feature in RAW_BASE_FEATURES:
        registry_rows.append(
            {
                "feature": feature,
                "group": "RAW_BASE_FEATURES",
                "included_in_processed": feature in df_fe.columns,
                "role": "baseline",
            }
        )

    for feature in TEMPORAL_FEATURES:
        registry_rows.append(
            {
                "feature": feature,
                "group": "TEMPORAL_FEATURES",
                "included_in_processed": feature in df_fe.columns,
                "role": "baseline",
            }
        )

    for feature in SPATIAL_CORE_FEATURES:
        registry_rows.append(
            {
                "feature": feature,
                "group": "SPATIAL_CORE_FEATURES",
                "included_in_processed": feature in df_fe.columns,
                "role": "baseline",
            }
        )

    for feature in CANDIDATE_FEATURES:
        registry_rows.append(
            {
                "feature": feature,
                "group": "CANDIDATE_FEATURES",
                "included_in_processed": feature in df_fe.columns,
                "role": "candidate",
            }
        )

    registry_df = pd.DataFrame(registry_rows)
    registry_df.to_csv(registry_path, index=False)

    # -----------------------------
    # Print summary
    # -----------------------------
    print_dataset_summary(df_fe, "Feature Table")

    print("\n" + "=" * 70)
    print("Feature Table Build Completed")
    print("=" * 70)
    print(f"Raw input:       {raw_path}")
    print(f"Interim output:  {interim_path}")
    print(f"Processed output:{processed_path}")
    print(f"Registry output: {registry_path}")

    print("\nIncluded baseline feature groups:")
    print(f"- RAW_BASE_FEATURES: {RAW_BASE_FEATURES}")
    print(f"- TEMPORAL_FEATURES: {TEMPORAL_FEATURES}")
    print(f"- SPATIAL_CORE_FEATURES: {SPATIAL_CORE_FEATURES}")

    print("\nExcluded candidate feature groups from processed baseline:")
    print(f"- CANDIDATE_FEATURES: {CANDIDATE_FEATURES}")


if __name__ == "__main__":
    main()