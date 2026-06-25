TARGETS = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]

# 1) 原始基线：只来自 cleaned_data.csv 的原始输入列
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

# 2) 时间特征：虽然来自 Sample Date，但通常值得纳入一个“扩展基线”
TEMPORAL_FEATURES = [
    "month",
    "dayofyear",
    "month_sin",
    "month_cos",
    "season",
]

# 3) 你想作为主干长期保留的空间特征
# 先只保留最稳、最容易解释的，不把所有空间工程项都塞进去
SPATIAL_CORE_FEATURES = [
    "lat_lon",
    "lat2",
    "lon2",
]

# 4) 候选特征：需要单独 screening，不默认进 baseline
CANDIDATE_FEATURES = [
    "geo_cluster",
    "nn_dist_1",
    "nn_dist_2",
    "nn_dist_3",
    "NDMI_MNDWI_interaction",
    "pet_NDMI_interaction",
    "pet_MNDWI_interaction",
]

# 严格 baseline：最干净的原始 baseline
STRICT_BASELINE_FEATURES = RAW_BASE_FEATURES

# 扩展 baseline：原始 + 时间 + 少量稳健空间项
EXTENDED_BASELINE_FEATURES = (
    RAW_BASE_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_CORE_FEATURES
)

ALL_FEATURES_FOR_SELECTION = list(dict.fromkeys(
    RAW_BASE_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_CORE_FEATURES
    + CANDIDATE_FEATURES
))

FINAL_CORE_FEATURES = list(dict.fromkeys(
    RAW_BASE_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_CORE_FEATURES
))