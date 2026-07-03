import sys
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.target_profiles import TARGET_PROFILES, build_estimator_for_profile

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "df_final.csv"
TRAIN_LATEST_PATH = PROJECT_ROOT / "data" / "processed" / "df_final_latest.csv"
TRAIN_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "processed"
TEST_PATH = PROJECT_ROOT / "data" / "submissions" / "test.csv"
SUBMISSION_TEMPLATE_PATH = PROJECT_ROOT / "data" / "submissions" / "submission_template.csv"
SUBMISSION_OUTPUT_PATH = PROJECT_ROOT / "data" / "submissions" / "submission.csv"


def load_training_table(required_features: list[str]) -> pd.DataFrame:
    candidate_paths = [TRAIN_PATH, TRAIN_LATEST_PATH]
    if TRAIN_OUTPUTS_DIR.exists():
        candidate_paths.extend(sorted(TRAIN_OUTPUTS_DIR.glob("df_final*.csv"), reverse=True))

    for path in candidate_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        missing = [col for col in required_features if col not in df.columns]
        if not missing:
            if path != TRAIN_PATH:
                print(f"Using fallback training table: {path}")
            return df

    raise ValueError(
        f"No training table contains all required profile features: {required_features}"
    )


def add_missing_candidate_features(test_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    test_df = test_df.copy()

    interaction_specs = {
        "NDMI_MNDWI_interaction": ("NDMI", "MNDWI"),
        "pet_NDMI_interaction": ("pet", "NDMI"),
        "pet_MNDWI_interaction": ("pet", "MNDWI"),
    }
    for feature, (left, right) in interaction_specs.items():
        if feature not in test_df.columns and left in test_df.columns and right in test_df.columns:
            test_df[feature] = test_df[left] * test_df[right]

    spatial_candidates = ["geo_cluster", "nn_dist_1", "nn_dist_2", "nn_dist_3"]
    needs_spatial = any(feature not in test_df.columns for feature in spatial_candidates)
    if needs_spatial and {"Latitude", "Longitude"}.issubset(test_df.columns):
        train_coords = train_df[["Latitude", "Longitude"]].astype(float).to_numpy()
        test_coords = test_df[["Latitude", "Longitude"]].astype(float).to_numpy()

        if "geo_cluster" not in test_df.columns:
            n_clusters = min(8, len(train_df))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(train_coords)
            test_df["geo_cluster"] = kmeans.predict(test_coords).astype(int)

        missing_nn = [feature for feature in spatial_candidates[1:] if feature not in test_df.columns]
        if missing_nn:
            n_neighbors = min(3, len(train_df))
            nn = NearestNeighbors(n_neighbors=n_neighbors)
            nn.fit(train_coords)
            distances, _ = nn.kneighbors(test_coords)

            for idx, feature in enumerate(["nn_dist_1", "nn_dist_2", "nn_dist_3"]):
                if feature not in test_df.columns:
                    if idx < distances.shape[1]:
                        test_df[feature] = distances[:, idx]
                    else:
                        test_df[feature] = distances[:, -1]

    return test_df


def main():
    required_profile_features = sorted(
        {
            feature
            for profile in TARGET_PROFILES.values()
            for feature in profile["feature_set"]
        }
    )
    train_df = load_training_table(required_profile_features)
    test_df = pd.read_csv(TEST_PATH)
    test_df = add_missing_candidate_features(test_df, train_df)
    submission = pd.read_csv(SUBMISSION_TEMPLATE_PATH)

    for target, profile in TARGET_PROFILES.items():
        features = profile["feature_set"]
        missing_train = [col for col in features + [target] if col not in train_df.columns]
        missing_test = [col for col in features if col not in test_df.columns]

        if missing_train:
            raise ValueError(f"Missing training columns for {target}: {missing_train}")
        if missing_test:
            raise ValueError(f"Missing test columns for {target}: {missing_test}")

        data = train_df[features + [target]].dropna().copy()
        X_train = data[features]
        y_train = data[target]
        X_test = test_df[features]

        model = build_estimator_for_profile(profile)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        submission[target] = preds.clip(min=0)

        print(
            f"{target}: {profile['model_name']} | "
            f"{len(features)} features | transform={profile['transform']}"
        )

    SUBMISSION_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_OUTPUT_PATH, index=False)
    print(f"Submission saved to: {SUBMISSION_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
