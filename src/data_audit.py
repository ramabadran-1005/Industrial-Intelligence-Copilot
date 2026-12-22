import json
from pathlib import Path

import pandas as pd

from src.experiment_registry import fingerprint_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "data_audit"

SENSOR_COLUMNS = [
    "temperature_c",
    "vibration_mm_s",
    "current_a",
    "noise_db"
]


def audit_dataset(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_sensors = [
        col for col in SENSOR_COLUMNS if col not in df.columns
    ]

    if missing_sensors:
        raise ValueError(
            f"Missing expected sensor columns: {missing_sensors}"
        )

    numeric = df[SENSOR_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )

    report = {
        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "fingerprint_sha256": fingerprint_dataframe(df)
        },
        "missing_values": {
            col: int(df[col].isna().sum())
            for col in df.columns
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "sensor_statistics": {},
        "class_balance": {},
        "timestamp_quality": {},
        "quality_checks": {}
    }

    for col in SENSOR_COLUMNS:
        values = numeric[col]

        report["sensor_statistics"][col] = {
            "mean": float(values.mean()) if values.notna().any() else None,
            "std": float(values.std()) if values.notna().any() else None,
            "min": float(values.min()) if values.notna().any() else None,
            "max": float(values.max()) if values.notna().any() else None,
            "missing_or_non_numeric": int(values.isna().sum()),
            "outlier_count_iqr": 0
        }

        clean = values.dropna()

        if len(clean) >= 4:
            q1 = clean.quantile(0.25)
            q3 = clean.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            report["sensor_statistics"][col][
                "outlier_count_iqr"
            ] = int(((clean < lower) | (clean > upper)).sum())

    if "is_abnormal" in df.columns:
        counts = df["is_abnormal"].value_counts(dropna=False)

        report["class_balance"] = {
            str(label): int(count)
            for label, count in counts.items()
        }

    if "timestamp" in df.columns:
        timestamps = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )

        valid = timestamps.dropna().sort_values()
        differences = valid.diff().dropna()

        report["timestamp_quality"] = {
            "invalid_timestamps": int(timestamps.isna().sum()),
            "duplicate_timestamps": int(
                timestamps.duplicated().sum()
            ),
            "median_interval_seconds": (
                float(differences.dt.total_seconds().median())
                if not differences.empty else None
            ),
            "minimum_interval_seconds": (
                float(differences.dt.total_seconds().min())
                if not differences.empty else None
            ),
            "maximum_interval_seconds": (
                float(differences.dt.total_seconds().max())
                if not differences.empty else None
            )
        }

    report["quality_checks"] = {
        "has_missing_values": bool(df.isna().any().any()),
        "has_duplicate_rows": bool(df.duplicated().any()),
        "has_invalid_sensor_values": bool(
            numeric.isna().any().any()
        ),
        "has_ground_truth": "is_abnormal" in df.columns,
        "has_timestamp": "timestamp" in df.columns
    }

    return report


def save_audit_report(report: dict) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "latest_audit.json"

    with open(output_path, "w") as file:
        json.dump(report, file, indent=4)

    return output_path
