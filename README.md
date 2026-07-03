# EY AI & Data Challenge 2026 — Water Quality Prediction

This repository contains our machine learning pipeline for the [**2026 EY AI & Data Challenge**](https://challenge.ey.com/challenges/2026-optimizing-clean-water-supply/overview
), which focuses on predicting river water quality parameters in South Africa using satellite, climate, spatial, and temporal features.


The challenge objective is to predict three water quality targets:

- **Total Alkalinity**
- **Electrical Conductance**
- **Dissolved Reactive Phosphorus**

While the final leaderboard result was limited, the main contribution of this project is the construction of a systematic and reusable **feature admission pipeline**. Instead of manually adding features and judging them by intuition, the project builds an experimental SOP for generating, screening, selecting, and deploying features across multiple water quality targets.

---

## Project Overview

The original benchmark model provided a basic modeling workflow using water quality data, Landsat-derived spectral features, and TerraClimate variables. Our work extends that baseline by adding:

1. structured temporal features,
2. spatial polynomial features,
3. candidate spatial and interaction features,
4. feature registry and feature admission logic,
5. target-specific final feature sets,
6. model comparison and hyperparameter tuning,
7. automated submission generation.

The project is designed around the idea that different water quality targets may respond to different environmental signals. Therefore, feature selection and model configuration should be evaluated **per target**, rather than assuming one universal feature set for all three outputs.

---

## Repository Structure

```text
EY_Machine_learning/
│
├── data/
│   ├── raw/
│   │   └── cleaned_data.csv
│   ├── interim/
│   │   └── origin_feature.csv
│   ├── processed/
│   │   ├── df_fe.csv
│   │   ├── df_final.csv
│   │   ├── final_feature_table.csv
│   │   └── target_feature_table.csv
│   └── submissions/
│       ├── test.csv
│       ├── submission_template.csv
│       └── submission.csv
│
├── experiments/
│   └── results/
│       ├── feature_screen_baseline_cv.csv
│       ├── feature_screen_detailed.csv
│       ├── feature_screen_by_target.csv
│       ├── feature_screen_summary.csv
│       ├── feature_table_registry.csv
│       ├── feature_importance/
│       └── hyperparameter_tuning/
│
├── scripts/
│   ├── build_feature_table.py
│   ├── run_feature_screen.py
│   ├── run_feature_importance.py
│   ├── run_build_final_dataset.py
│   ├── run_hyperparameter_tuning.py
│   └── make_submission.py
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── feature_registry.py
│   ├── final_features.py
│   ├── target_profiles.py
│   ├── models.py
│   └── evaluate.py
│
├── requirements.txt
└── README.md
```

---

## Pipeline Design

1. Raw Data Loading

The project expects the cleaned training dataset to be placed at:

```
data/raw/cleaned_data.csv
```

The minimum required columns include:

- geographic variables: Latitude, Longitude
- date variable: Sample Date
- Landsat / spectral features: nir, green, swir16, swir22, NDMI, MNDWI
- climate feature: pet

- target columns:
```
Total Alkalinity
Electrical Conductance
Dissolved Reactive Phosphorus
```

The raw dataset is loaded through a lightweight data loader and then passed into the feature construction pipeline.

2. Feature Engineering

The feature engineering layer is divided into four groups.

2.1 Raw Baseline Features

These are the original modeling inputs retained from the cleaned dataset:

```python
RAW_BASE_FEATURES = [
    "Latitude",
    "Longitude",
    "nir",
    "green",
    "swir16",
    "swir22",
    "NDMI",
    "MNDWI",
    "pet",
]
```

These features form the strict baseline and preserve the original environmental signal from Landsat and TerraClimate inputs.

2.2 Temporal Features

Water quality is strongly influenced by seasonality, rainfall patterns, and annual cycles. The pipeline extracts:

``` python
TEMPORAL_FEATURES = [
    "month",
    "dayofyear",
    "month_sin",
    "month_cos",
    "season",
]
```

The sine/cosine encoding is used because months are cyclical: December and January should be treated as close in time rather than numerically far apart.

2.3 Spatial Core Features

Spatial patterns are important because water quality often exhibits geographic autocorrelation. The core spatial features include:

```python
SPATIAL_CORE_FEATURES = [
    "lat_lon",
    "lat2",
    "lon2",
]
```

These features help tree-based models capture nonlinear geographic structure without requiring a full GIS pipeline.

2.4 Candidate Features

Candidate features are generated but not automatically trusted. They must pass the screening pipeline before being admitted into the final modeling set.

```python
CANDIDATE_FEATURES = [
    "geo_cluster",
    "nn_dist_1",
    "nn_dist_2",
    "nn_dist_3",
    "NDMI_MNDWI_interaction",
    "pet_NDMI_interaction",
    "pet_MNDWI_interaction",
]
```

Candidate features include:

- Geo-cluster features from KMeans clustering.
- Nearest-neighbor distance features that approximate local sampling density and spatial similarity.
- Interaction features between moisture/water-related spectral indices and climate variables.

---

## Feature Registry

A feature registry is generated to track:

- feature name,
- feature group,
- feature role,
- whether the feature was successfully generated,
- whether the feature requires admission screening.

This makes the pipeline auditable and easier to maintain when new features are added by different team members.

Instead of treating the feature table as a black box, the registry records which variables are core features and which variables are experimental candidates.

---

## Feature Admission Framework

The key technical highlight of this project is the feature admission pipeline.

The goal is to avoid blindly adding every engineered feature into the final model. Each candidate feature is tested against the extended baseline using multiple validation strategies.

### Validation Strategies

The feature screening script evaluates features using:

- Random K-Fold CV
- Spatial Group K-Fold
- Temporal Group K-Fold

This design tests whether a feature improves performance only under a random split, or whether it remains useful when evaluated under more realistic spatial and temporal generalization settings.

### Admission Logic

For each candidate feature and each target, the pipeline calculates:

- baseline CV R²,
- trial CV R²,
- delta versus baseline,
- mean delta,
- minimum delta,
- number of improved CV strategies.

Each candidate receives a target-level decision:

```
accept / watch / reject
```

The logic is intentionally conservative:

- accept: the feature improves average performance, does not materially hurt the worst split, and improves at least two CV strategies.
- watch: the feature has weak but positive evidence.
- reject: the feature does not show reliable incremental value.

This allows the team to separate promising features from noisy or redundant ones.

---

## Target-Specific Feature Selection

A major lesson from this project is that the three targets should not necessarily share the same final feature set.

The final feature builder creates target-specific feature tables. Candidate features can be admitted for one target but excluded from another.

This matters because:

- Total Alkalinity may be more sensitive to geology, location, and hydrological balance.
- Electrical Conductance may respond more strongly to salinity, evaporation, and urban / agricultural runoff.
- Dissolved Reactive Phosphorus may be more seasonal and runoff-driven.

The final feature set is therefore built from:

- core features,
- accepted candidate features,
- watched candidate features that are also supported by feature importance stability.

---

## Model Layer

The repository supports multiple regression models:

- Linear Ridge Regression
- Random Forest
- XGBoost
- LightGBM

The baseline model is Random Forest, while the more advanced modeling layer uses XGBoost and LightGBM for nonlinear tabular prediction.

Hyperparameter tuning is performed separately for each target using RandomizedSearchCV. The tuning script compares RF, XGBoost, and LightGBM and saves:

```
experiments/results/hyperparameter_tuning/best_params_all_targets.csv
experiments/results/hyperparameter_tuning/tuned_model_comparison.csv
```

If tuned parameters are available, the submission pipeline loads the best target-level model configuration. If not, it falls back to a default XGBoost configuration.

---

## Submission Generation

The submission script performs the final training and prediction process:

loads the final training feature table,
loads the test set,
reconstructs missing candidate features for test data when possible,
trains one model per target using the target-specific profile,
clips negative predictions to zero,
writes the final submission file.

### Output:

```
data/submissions/submission.csv
```

---

## How to Run
1. Install dependencies

```python
pip install -r requirements.txt
```

3. Prepare input files

Place the cleaned training data at:

```
data/raw/cleaned_data.csv
```

Place the test and submission template files at:

```
data/submissions/test.csv
data/submissions/submission_template.csv
```

3. Build the feature table

```python
python scripts/build_feature_table.py
```

This generates:

```
data/interim/origin_feature.csv
data/processed/df_fe.csv
experiments/results/feature_table_registry.csv
```

4. Run feature screening

``` python
python scripts/run_feature_screen.py
```

This generates:

```
experiments/results/feature_screen_baseline_cv.csv
experiments/results/feature_screen_detailed.csv
experiments/results/feature_screen_by_target.csv
experiments/results/feature_screen_summary.csv
```

5. Run feature importance analysis

```
python scripts/run_feature_importance.py
```

This generates feature importance CSVs and plots under:

```
experiments/results/feature_importance/
```

6. Build the final target-specific dataset

```
python scripts/run_build_final_dataset.py
```

This generates:

```
data/processed/final_feature_table.csv
data/processed/target_feature_table.csv
data/processed/df_final.csv
```

7. Run hyperparameter tuning

```
python scripts/run_hyperparameter_tuning.py
```

This generates:

```
experiments/results/hyperparameter_tuning/best_params_all_targets.csv
experiments/results/hyperparameter_tuning/tuned_model_comparison.csv
```

8. Generate final submission

```
python scripts/make_submission.py
```

This generates:

```
data/submissions/submission.csv
```

---

## Technical Highlights

1. Feature Admission Instead of Feature Stacking

The project does not simply add all engineered features into the model. It introduces a structured admission process that evaluates each candidate feature against the baseline across multiple targets and validation strategies.

This is the main technical contribution of the repository.

2. Multi-Target Evaluation

The challenge is evaluated across three target variables, so the pipeline avoids optimizing only one target. Candidate features are evaluated separately for each water quality parameter.

This makes the workflow better aligned with the competition objective.

3. Spatial and Temporal Robustness Checks

Random train-test splits can overestimate model performance when data has strong spatial or temporal structure. The project therefore adds spatial and temporal group validation to test whether features generalize beyond nearby samples or similar time periods.

4. Target-Specific Modeling Profiles

Each target can use a different feature set and model configuration. This is important because alkalinity, electrical conductance, and phosphorus are driven by different environmental mechanisms.

5. Auditability and Reproducibility

The pipeline saves intermediate files, registry outputs, feature screening results, feature importance results, final feature tables, model comparison results, and final submissions.

This makes the modeling process easier to review, debug, and explain.

6. Competition-Oriented SOP

The repository is structured as a repeatable modeling SOP:

raw data
→ feature table
→ feature registry
→ candidate screening
→ feature importance
→ final target-specific feature set
→ model tuning
→ submission

This structure supports team collaboration and future feature expansion.

---

## Current Limitations

The final performance was limited, mainly because the project prioritized building a robust feature evaluation framework within a short timeline rather than deeply optimizing each target individually.

### Known limitations include:

- Limited target-specific modeling depth

Each target should ideally have its own preprocessing, transformation, feature set, and model search strategy. The current version supports target-specific feature sets, but target-specific model design can be expanded further.

- Limited external environmental data

The current branch mainly uses existing Landsat / TerraClimate-derived features and engineered spatial-temporal variables. Additional public datasets could improve predictive signal.

- Candidate features are still relatively conservative

The current candidate list includes spatial clusters, nearest-neighbor distances, and a small number of interactions. More hydrology-aware features could be tested.

### Potential spatial leakage risk

The repository introduces spatial group validation, but a more rigorous geospatial cross-validation design could further reduce over-optimistic estimates.

- No advanced target transformation yet

Dissolved Reactive Phosphorus is often skewed and may benefit from log transformation, clipping, or two-stage modeling. The current target profile still uses identity transformation.

- No ensemble submission layer yet

The current submission pipeline trains one model per target. A weighted ensemble of RF, XGBoost, LightGBM, and target-specific variants may improve leaderboard stability.

---

## Future Optimization Roadmap

1. Build Fully Separate Target Pipelines

Future versions should treat the three targets as separate modeling problems:

Total Alkalinity pipeline
Electrical Conductance pipeline
Dissolved Reactive Phosphorus pipeline

Each target should have its own:

feature set,
target transformation,
model family,
hyperparameter search space,
validation strategy,
error analysis.

This is likely the most important next step.

2. Add Target Transformations

Suggested experiments:

log1p transformation for skewed targets,
clipping extreme target values,
robust scaling,
two-stage classification + regression for highly uneven target distributions.

This may be especially useful for Dissolved Reactive Phosphorus.

3. Expand TerraClimate Features

The current feature table includes pet, but future versions should test additional climate and hydrological variables, such as:

precipitation,
soil moisture,
runoff,
vapor pressure deficit,
drought index,
maximum / minimum temperature,
actual evapotranspiration.

These variables can better represent runoff, dilution, concentration, and climate-driven water quality variation.

4. Add Land Cover and Human Activity Proxies

Future feature expansion should include publicly available datasets related to:

agriculture,
urbanization,
mining,
population density,
elevation,
slope,
watershed / catchment boundaries,
distance to cropland,
distance to urban areas,
distance to river networks.

These features are likely important for phosphorus and electrical conductance.

5. Improve Geospatial Cross-Validation

Current spatial validation uses geographic bins or geo-clusters. Future work can improve this by using:

leave-region-out validation,
watershed-level grouping,
river-level grouping,
station-level grouping,
spatial buffer validation.

This would provide a more realistic estimate of model transferability to unseen locations.

6. Add Ensemble Modeling

Future submissions can combine:

tuned Random Forest,
tuned XGBoost,
tuned LightGBM,
target-specific models,
transformed-target models.

A simple weighted average or stacking model may improve leaderboard stability.

7. Automate Experiment Tracking

The current pipeline saves CSV outputs, but future versions could add:

MLflow,
Weights & Biases,
experiment IDs,
config files,
automatic comparison dashboards.

This would make the SOP more scalable and easier for team collaboration.

8. Strengthen Error Analysis

Future versions should analyze errors by:

target,
river,
region,
season,
high-value vs low-value samples,
spatial cluster,
prediction residuals.

This can help identify whether the model fails because of missing environmental features, poor target transformation, or weak generalization to unseen locations.

## Key Takeaway

Although the final score was not ideal, this project produced a valuable modeling framework: a reproducible, auditable, and target-aware machine learning SOP for environmental prediction.

The main technical value is not a single model result, but the construction of a systematic pipeline that can decide whether a feature deserves to enter the final model.

This makes the project a strong example of:

feature engineering discipline,
model evaluation design,
target-specific ML workflow,
reproducible experimentation,
and practical lessons learned from a real data challenge.
