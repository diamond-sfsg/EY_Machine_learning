import pandas as pd
import numpy as np
from pathlib import Path


# =========================================================
# Paths
# =========================================================
BASE_DIR = Path("data/submissions")

SUBMISSION_TEMPLATE_PATH = BASE_DIR / "submission_template.csv"
LANDSAT_FEATURES_PATH = BASE_DIR / "landsat_features_validation.csv"
TERRACLIMATE_FEATURES_PATH = BASE_DIR / "terraclimate_features_validation.csv"

TEST_OUTPUT_PATH = BASE_DIR / "test.csv"
SUBMISSION_OUTPUT_PATH = BASE_DIR / "submission.csv"


# =========================================================
# Config
# =========================================================
FEATURES = [
    "Latitude",
    "Longitude",
    "nir",
    "green",
    "swir16",
    "swir22",
    "NDMI",
    "MNDWI",
    "pet",
    "month",
    "dayofyear",
    "month_sin",
    "month_cos",
    "season",
    "lat_lon",
    "lat2",
    "lon2",
]

TARGETS = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]



# =========================================================
# Feature Engineering
# =========================================================

def add_time_features(df: pd.DataFrame, date_col: str = "Sample Date") -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    df["month"] = df[date_col].dt.month
    df["dayofyear"] = df[date_col].dt.dayofyear

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # season: 和你训练集保持一致即可
    # 这里用最常见的季度编码
    def get_season(month: int) -> int:
        if month in [12, 1, 2]:
            return 1
        elif month in [3, 4, 5]:
            return 2
        elif month in [6, 7, 8]:
            return 3
        else:
            return 4

    df["season"] = df["month"].apply(get_season)
    return df


def add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lat_lon"] = df["Latitude"] * df["Longitude"]
    df["lat2"] = df["Latitude"] ** 2
    df["lon2"] = df["Longitude"] ** 2
    return df


# =========================================================
# Build test.csv for prediction
# =========================================================
def build_test_features(
    submission_template_path: Path,
    landsat_features_path: Path,
    terraclimate_features_path: Path,
    test_output_path: Path,
) -> pd.DataFrame:
    """
    Build final validation feature table for prediction and save as test.csv
    """

    submission_template = pd.read_csv(submission_template_path)
    landsat_df = pd.read_csv(landsat_features_path)
    terraclimate_df = pd.read_csv(terraclimate_features_path)

    # ---- standardize dates if present ----
    submission_template["Sample Date"] = pd.to_datetime(
    submission_template["Sample Date"],
    dayfirst=True
)

    if "Sample Date" in landsat_df.columns:
       landsat_df["Sample Date"] = pd.to_datetime(
    landsat_df["Sample Date"],
    dayfirst=True
)

    if "Sample Date" in terraclimate_df.columns:
        terraclimate_df["Sample Date"] = pd.to_datetime(
    terraclimate_df["Sample Date"],
    dayfirst=True
)

    # ---- build base from template ----
    test_base = submission_template.copy()
    test_base = add_time_features(test_base, date_col="Sample Date")
    test_base = add_spatial_features(test_base)

    # ---- merge landsat features ----
    landsat_merge_keys = ["Latitude", "Longitude"]
    if "Sample Date" in landsat_df.columns:
        landsat_merge_keys = ["Latitude", "Longitude", "Sample Date"]

    test_merged = test_base.merge(
        landsat_df,
        on=landsat_merge_keys,
        how="left"
    )

    # ---- merge terraclimate features ----
    terraclimate_merge_keys = ["Latitude", "Longitude"]
    if "Sample Date" in terraclimate_df.columns:
        terraclimate_merge_keys = ["Latitude", "Longitude", "Sample Date"]

    test_merged = test_merged.merge(
        terraclimate_df,
        on=terraclimate_merge_keys,
        how="left"
    )

    # ---- drop template target columns if they exist ----
    for col in TARGETS:
        if col in test_merged.columns:
            # 避免 template 中空 target 干扰
            # 如果 merge 后出现同名列，也统一清理再只保留 feature
            pass

    # ---- check required features ----
    missing_features = [col for col in FEATURES if col not in test_merged.columns]
    if missing_features:
        raise ValueError(f"Missing required features in test set: {missing_features}")

    # ---- final X_test ----
    X_test = test_merged[FEATURES].copy()

    # ---- save test.csv ----
    X_test.to_csv(test_output_path, index=False)

    print(f"Saved test features to: {test_output_path}")
    print("X_test shape:", X_test.shape)
    print("X_test columns:", X_test.columns.tolist())

    return X_test


# =========================================================
# Build final submission.csv after prediction
# =========================================================
def build_submission_file(
    submission_template_path: Path,
    predictions: pd.DataFrame,
    submission_output_path: Path,
) -> pd.DataFrame:
    """
    predictions must contain exactly:
    - Total Alkalinity
    - Electrical Conductance
    - Dissolved Reactive Phosphorus
    """

    submission = pd.read_csv(submission_template_path)

    required_pred_cols = TARGETS.copy()
    missing_pred_cols = [col for col in required_pred_cols if col not in predictions.columns]
    if missing_pred_cols:
        raise ValueError(f"Missing prediction columns: {missing_pred_cols}")

    if len(submission) != len(predictions):
        raise ValueError(
            f"Row mismatch: template has {len(submission)} rows but predictions has {len(predictions)} rows."
        )

    for col in TARGETS:
        submission[col] = predictions[col].values

    submission.to_csv(submission_output_path, index=False)
    print(f"Saved final submission to: {submission_output_path}")

    return submission


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    X_test = build_test_features(
        submission_template_path=SUBMISSION_TEMPLATE_PATH,
        landsat_features_path=LANDSAT_FEATURES_PATH,
        terraclimate_features_path=TERRACLIMATE_FEATURES_PATH,
        test_output_path=TEST_OUTPUT_PATH,
    )