import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def add_temporal_features(df: pd.DataFrame, date_col: str = "Sample Date") -> pd.DataFrame:
    df = df.copy()

    if date_col not in df.columns:
        raise ValueError(f"'{date_col}' not found in DataFrame.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    if df[date_col].isna().any():
        raise ValueError(f"Some values in '{date_col}' could not be parsed as datetime.")

    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["dayofyear"] = df[date_col].dt.dayofyear

    month_to_season = {
        12: 1, 1: 1, 2: 1,
        3: 2, 4: 2, 5: 2,
        6: 3, 7: 3, 8: 3,
        9: 4, 10: 4, 11: 4,
    }
    df["season"] = df["month"].map(month_to_season).astype(int)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def add_spatial_polynomial_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_cols = ["Latitude", "Longitude"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for spatial features: {missing}")

    df["lat_lon"] = df["Latitude"] * df["Longitude"]
    df["lat2"] = df["Latitude"] ** 2
    df["lon2"] = df["Longitude"] ** 2

    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_cols = ["NDMI", "MNDWI", "pet"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for interaction features: {missing}")

    df["NDMI_MNDWI_interaction"] = df["NDMI"] * df["MNDWI"]
    df["pet_NDMI_interaction"] = df["pet"] * df["NDMI"]
    df["pet_MNDWI_interaction"] = df["pet"] * df["MNDWI"]

    return df


def add_spatial_candidate_features(
    df: pd.DataFrame,
    n_clusters: int = 8,
    n_neighbors: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    df = df.copy()

    required_cols = ["Latitude", "Longitude"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for spatial candidates: {missing}")

    coords = df[required_cols].astype(float).to_numpy()
    n_samples = len(df)
    if n_samples == 0:
        df["geo_cluster"] = pd.Series(dtype=int)
        for rank in range(1, n_neighbors + 1):
            df[f"nn_dist_{rank}"] = pd.Series(dtype=float)
        return df

    effective_clusters = max(1, min(n_clusters, n_samples))
    kmeans = KMeans(
        n_clusters=effective_clusters,
        random_state=random_state,
        n_init=10,
    )
    df["geo_cluster"] = kmeans.fit_predict(coords).astype(int)

    # Query one extra neighbor because the nearest point is the row itself.
    effective_neighbors = min(n_neighbors + 1, n_samples)
    nn = NearestNeighbors(n_neighbors=effective_neighbors)
    nn.fit(coords)
    distances, _ = nn.kneighbors(coords)

    available_neighbor_distances = distances[:, 1:]
    for rank in range(1, n_neighbors + 1):
        if rank <= available_neighbor_distances.shape[1]:
            df[f"nn_dist_{rank}"] = available_neighbor_distances[:, rank - 1]
        else:
            df[f"nn_dist_{rank}"] = np.nan

    return df


def add_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_spatial_candidate_features(df)
    df = add_interaction_features(df)
    return df


def clean_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def build_feature_table(
    df: pd.DataFrame,
    include_temporal: bool = True,
    include_spatial_core: bool = True,
    include_spatial_candidates: bool = False,
    include_interactions: bool = False,
    include_all_candidates: bool = False,
    clean_output: bool = True,
    date_col: str = "Sample Date",
) -> pd.DataFrame:
    df_out = df.copy()

    if include_temporal:
        df_out = add_temporal_features(df_out, date_col=date_col)

    if include_spatial_core:
        df_out = add_spatial_polynomial_features(df_out)

    if include_all_candidates:
        df_out = add_candidate_features(df_out)
    else:
        if include_spatial_candidates:
            df_out = add_spatial_candidate_features(df_out)

        if include_interactions:
            df_out = add_interaction_features(df_out)

    if clean_output:
        df_out = clean_feature_table(df_out)

    return df_out
