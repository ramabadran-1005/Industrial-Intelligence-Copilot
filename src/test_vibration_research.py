import json
from pathlib import Path

import pandas as pd

from src.data_generator import generate_motor_data
from src.experiment_registry import (
    create_experiment,
    log_metrics,
    log_artifact,
    fingerprint_dataframe
)

OUTPUT = Path("results/vibration_research")
OUTPUT.mkdir(parents=True, exist_ok=True)

SENSORS = [
    "temperature_c",
    "vibration_mm_s",
    "current_a",
    "noise_db"
]

# Generate the dataset
df = generate_motor_data()

# Define operating-load groups
df["load_band"] = pd.cut(
    df["load_pct"],
    bins=[-1, 25, 50, 75, 100],
    labels=["Low", "Medium", "High", "Very High"]
)

# 1. Compare normal vs abnormal sensor distributions
class_stats = df.groupby(
    "is_abnormal",
    observed=True
)[SENSORS].agg(
    ["count", "mean", "std", "median"]
)

class_stats.to_csv(OUTPUT / "class_sensor_statistics.csv")

# 2. Investigate vibration by scenario
scenario_stats = df.groupby(
    "scenario",
    observed=True
)["vibration_mm_s"].agg(
    ["count", "mean", "std", "median", "min", "max"]
)

scenario_stats.to_csv(OUTPUT / "scenario_vibration_statistics.csv")

# 3. Investigate vibration by operating load
load_stats = df.groupby(
    "load_band",
    observed=True
)["vibration_mm_s"].agg(
    ["count", "mean", "std", "median"]
)

load_stats.to_csv(OUTPUT / "load_vibration_statistics.csv")

# 4. Compare vibration distributions by class and load
class_load_stats = df.groupby(
    ["is_abnormal", "load_band"],
    observed=True
)["vibration_mm_s"].agg(
    ["count", "mean", "std", "median"]
)

class_load_stats.to_csv(
    OUTPUT / "class_load_vibration_statistics.csv"
)

# 5. Calculate global IQR boundaries
q1 = df["vibration_mm_s"].quantile(0.25)
q3 = df["vibration_mm_s"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

df["global_iqr_outlier"] = (
    (df["vibration_mm_s"] < lower) |
    (df["vibration_mm_s"] > upper)
)

outlier_analysis = df.groupby(
    "is_abnormal",
    observed=True
)["global_iqr_outlier"].agg(
    ["count", "sum", "mean"]
)

outlier_analysis.to_csv(
    OUTPUT / "vibration_outlier_by_class.csv"
)

# 6. Save research summary
summary = {
    "research_question": (
        "How do operating load and injected abnormal "
        "scenarios influence vibration distributions?"
    ),
    "dataset_hash": fingerprint_dataframe(df.drop(
        columns=["load_band", "global_iqr_outlier"]
    )),
    "global_iqr_lower": float(lower),
    "global_iqr_upper": float(upper),
    "global_iqr_outlier_count": int(
        df["global_iqr_outlier"].sum()
    ),
    "global_iqr_outlier_percentage": float(
        df["global_iqr_outlier"].mean() * 100
    ),
    "class_outlier_counts": {
        str(index): {
            "observations": int(row["count"]),
            "outliers": int(row["sum"]),
            "outlier_rate": float(row["mean"])
        }
        for index, row in outlier_analysis.iterrows()
    }
}

with open(OUTPUT / "research_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

# 7. Register the research experiment
experiment_id = create_experiment(
    experiment_name="Vibration Distribution Investigation",
    hypothesis=(
        "Vibration distributions differ across injected "
        "abnormal scenarios and operating loads."
    ),
    dataset_name="Synthetic Motor Dataset",
    dataset_hash=summary["dataset_hash"],
    model_name="Statistical Distribution Analysis",
    configuration={
        "sensor": "vibration_mm_s",
        "load_bins": 4,
        "outlier_method": "Global IQR",
        "iqr_multiplier": 1.5
    },
    protocol={
        "data_type": "synthetic",
        "analysis": [
            "class distribution",
            "scenario distribution",
            "load distribution",
            "class-load interaction",
            "global IQR outlier comparison"
        ],
        "limitation": (
            "Descriptive analysis only. No causal "
            "or real-world conclusions established."
        )
    },
    status="completed",
    conclusion="Distribution analysis recorded for investigation."
)

log_metrics(
    experiment_id,
    {
        "global_iqr_outlier_count": summary[
            "global_iqr_outlier_count"
        ],
        "global_iqr_outlier_percentage": summary[
            "global_iqr_outlier_percentage"
        ]
    },
    data_split="full_dataset"
)

for file in OUTPUT.iterdir():
    if file.is_file():
        log_artifact(
            experiment_id,
            "research_evidence",
            str(file),
            "Vibration distribution investigation"
        )

print("\n========== VIBRATION RESEARCH ==========")
print("\nCLASS STATISTICS")
print(class_stats)

print("\nSCENARIO STATISTICS")
print(scenario_stats)

print("\nLOAD STATISTICS")
print(load_stats)

print("\nCLASS AND LOAD STATISTICS")
print(class_load_stats)

print("\nOUTLIER ANALYSIS")
print(outlier_analysis)

print("\nRESEARCH EXPERIMENT ID:")
print(experiment_id)

print("\nEVIDENCE SAVED:")
print(OUTPUT.resolve())
