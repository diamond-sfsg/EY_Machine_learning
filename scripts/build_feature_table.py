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
)
from src.feature_registry import build_feature_registry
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


def save_csv_with_warning(df: pd.DataFrame, path: str, label: str):
    try:
        df.to_csv(path, index=False, encoding="utf-8")
        return True
    except PermissionError:
        print(f"[WARN] Could not write {label}; file may be open: {path}")
        return False


def save_csv_with_fallback(df: pd.DataFrame, path: str, fallback_path: str, label: str):
    if save_csv_with_warning(df, path, label):
        return path
    df.to_csv(fallback_path, index=False, encoding="utf-8")
    print(f"[WARN] Wrote {label} fallback to: {fallback_path}")
    return fallback_path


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
    df_fe = build_feature_table(
        df=df_raw,
        include_temporal=True,
        include_spatial_core=True,
        include_all_candidates=True,
        clean_output=True,
        date_col="Sample Date",
    )

    # -----------------------------
    # Validate processed structure
    # -----------------------------
    expected_processed_cols = (
        TARGETS
        + RAW_BASE_FEATURES
        + TEMPORAL_FEATURES
        + SPATIAL_CORE_FEATURES
        + CANDIDATE_FEATURES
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
    interim_saved = save_csv_with_warning(df_fe, interim_path, "interim output")
    processed_saved = save_csv_with_warning(df_fe, processed_path, "processed output")
    if not processed_saved:
        raise PermissionError(
            f"Could not write required processed output; close the file and rerun: {processed_path}"
        )

    # -----------------------------
    # Save feature registry table
    # -----------------------------
    registry_df = build_feature_registry(df_fe.columns.tolist())
    registry_saved_path = save_csv_with_fallback(
        registry_df,
        registry_path,
        os.path.join(PROJECT_ROOT, "experiments", "results", "feature_table_registry_latest.csv"),
        "feature registry",
    )

    # -----------------------------
    # Print summary
    # -----------------------------
    print_dataset_summary(df_fe, "Feature Table")

    print("\n" + "=" * 70)
    print("Feature Table Build Completed")
    print("=" * 70)
    print(f"Raw input:       {raw_path}")
    print(f"Interim output:  {interim_path if interim_saved else 'not updated'}")
    print(f"Processed output:{processed_path}")
    print(f"Registry output: {registry_saved_path}")

    print("\nIncluded baseline feature groups:")
    print(f"- RAW_BASE_FEATURES: {RAW_BASE_FEATURES}")
    print(f"- TEMPORAL_FEATURES: {TEMPORAL_FEATURES}")
    print(f"- SPATIAL_CORE_FEATURES: {SPATIAL_CORE_FEATURES}")

    print("\nGenerated candidate feature groups for screening/admission:")
    print(f"- CANDIDATE_FEATURES: {CANDIDATE_FEATURES}")


if __name__ == "__main__":
    main()
