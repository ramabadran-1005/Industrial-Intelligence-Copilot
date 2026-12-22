
import pandas as pd

SENSOR_THRESHOLDS = {
    "temperature_c": 75.0,
    "vibration_mm_s": 4.5,
    "current_a": 10.0,
    "noise_db": 75.0
}


def calculate_sensor_statistics(df: pd.DataFrame) -> pd.DataFrame:
    sensors = list(SENSOR_THRESHOLDS.keys())
    return df[sensors].agg(["mean", "std", "min", "max"]).T


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["temperature_alert"] = (
        result["temperature_c"] > SENSOR_THRESHOLDS["temperature_c"]
    )
    result["vibration_alert"] = (
        result["vibration_mm_s"] > SENSOR_THRESHOLDS["vibration_mm_s"]
    )
    result["current_alert"] = (
        result["current_a"] > SENSOR_THRESHOLDS["current_a"]
    )
    result["noise_alert"] = (
        result["noise_db"] > SENSOR_THRESHOLDS["noise_db"]
    )

    alert_columns = [
        "temperature_alert",
        "vibration_alert",
        "current_alert",
        "noise_alert"
    ]

    result["detected_abnormal"] = result[alert_columns].any(axis=1)

    return result


def generate_health_summary(df: pd.DataFrame) -> dict:
    monitored = detect_anomalies(df)

    return {
        "total_observations": int(len(monitored)),
        "abnormal_observations": int(
            monitored["detected_abnormal"].sum()
        ),
        "abnormal_percentage": float(
            round(monitored["detected_abnormal"].mean() * 100, 2)
        ),
        "latest_temperature": float(
            round(monitored["temperature_c"].iloc[-1], 2)
        ),
        "latest_vibration": float(
            round(monitored["vibration_mm_s"].iloc[-1], 2)
        ),
        "latest_current": float(
            round(monitored["current_a"].iloc[-1], 2)
        ),
        "latest_noise": float(
            round(monitored["noise_db"].iloc[-1], 2)
        )
    }
