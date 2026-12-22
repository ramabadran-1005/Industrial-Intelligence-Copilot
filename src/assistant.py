
import pandas as pd

from src.monitoring import (
    detect_anomalies,
    generate_health_summary
)


def answer_question(df: pd.DataFrame, question: str) -> str:
    question = question.lower().strip()

    monitored = detect_anomalies(df)
    summary = generate_health_summary(df)

    if "temperature" in question:
        return (
            f"Latest motor temperature: "
            f"{summary['latest_temperature']} °C"
        )

    if "vibration" in question:
        return (
            f"Latest vibration: "
            f"{summary['latest_vibration']} mm/s"
        )

    if "current" in question:
        return (
            f"Latest motor current: "
            f"{summary['latest_current']} A"
        )

    if "noise" in question:
        return (
            f"Latest noise: "
            f"{summary['latest_noise']} dB"
        )

    if "abnormal" in question or "alert" in question:
        return (
            f"The threshold detector flagged "
            f"{summary['abnormal_observations']} out of "
            f"{summary['total_observations']} observations "
            f"({summary['abnormal_percentage']}%). "
            "These are threshold alerts, not confirmed faults."
        )

    if "highest deviation" in question:
        sensors = [
            "temperature_c",
            "vibration_mm_s",
            "current_a",
            "noise_db"
        ]

        deviations = monitored[sensors].std()
        sensor = deviations.idxmax()

        return (
            f"Highest raw standard deviation: "
            f"{sensor} ({deviations[sensor]:.2f}). "
            "Note that different sensor units make raw "
            "standard deviations incomparable."
        )

    if "summary" in question:
        recent = df.tail(50)

        return (
            f"Last 50 observations:\n"
            f"Average temperature: "
            f"{recent['temperature_c'].mean():.2f} °C\n"
            f"Average vibration: "
            f"{recent['vibration_mm_s'].mean():.2f} mm/s\n"
            f"Average current: "
            f"{recent['current_a'].mean():.2f} A"
        )

    return (
        "I can report temperature, vibration, current, "
        "noise, threshold alerts and recent sensor summaries."
    )
