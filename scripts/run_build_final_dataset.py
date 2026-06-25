import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.config import TARGETS
from src.final_features import FINAL_FEATURE_TABLE, FINAL_FEATURE_TABLE_DF


def main():
    input_path = os.path.join(PROJECT_ROOT, "data", "processed", "df_fe.csv")
    output_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Missing input file: {input_path}")

    df = pd.read_csv(input_path)

    missing_features = [c for c in FINAL_FEATURE_TABLE if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing final features in df_fe.csv: {missing_features}")

    missing_targets = [c for c in TARGETS if c not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns in df_fe.csv: {missing_targets}")

    final_cols = FINAL_FEATURE_TABLE + TARGETS
    df_final = df[final_cols].copy()

    feature_table_path = os.path.join(output_dir, "final_feature_table.csv")
    final_data_path = os.path.join(output_dir, "df_final.csv")

    FINAL_FEATURE_TABLE_DF.to_csv(feature_table_path, index=False)
    df_final.to_csv(final_data_path, index=False)

    print("=" * 70)
    print("Final dataset built successfully")
    print("=" * 70)
    print(f"Number of final features: {len(FINAL_FEATURE_TABLE)}")
    print(f"Final feature table saved to: {feature_table_path}")
    print(f"Final dataset saved to: {final_data_path}")
    print("\nFinal features:")
    print(FINAL_FEATURE_TABLE)


if __name__ == "__main__":
    main()