import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor

# =====================================================
# PATHS
# =====================================================

TRAIN_PATH = Path("data/processed/df_final.csv")

TEST_PATH = Path("data/submissions/test.csv")

SUBMISSION_TEMPLATE_PATH = Path(
    "data/submissions/submission_template.csv"
)

SUBMISSION_OUTPUT_PATH = Path(
    "data/submissions/submission.csv"
)

# =====================================================
# FEATURES
# =====================================================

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

# =====================================================
# FINAL MODEL PARAMS (XGBoost)
# =====================================================

FINAL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "min_child_weight": 5,
    "gamma": 0.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "n_jobs": -1,
    "random_state": 42,
}

# =====================================================
# LOAD DATA
# =====================================================

print("Loading training data...")
train_df = pd.read_csv(TRAIN_PATH)

print("Loading test features...")
X_test = pd.read_csv(TEST_PATH)

print("Loading submission template...")
submission = pd.read_csv(SUBMISSION_TEMPLATE_PATH)

# 保证 feature 顺序一致
X_train = train_df[FEATURES]
X_test = X_test[FEATURES]

# =====================================================
# TRAIN + PREDICT
# =====================================================

for target in TARGETS:

    print(f"\nTraining model for {target}")

    y_train = train_df[target]

    model = XGBRegressor(**FINAL_PARAMS)

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # 防止负值
    preds = preds.clip(min=0)

    submission[target] = preds

# =====================================================
# SAVE SUBMISSION
# =====================================================

submission.to_csv(SUBMISSION_OUTPUT_PATH, index=False)

print("\nSubmission saved:")
print(SUBMISSION_OUTPUT_PATH)

print("\nPreview:")
print(submission.head())