
import numpy as np
import pandas as pd


def generate_motor_data(
    n_samples: int = 1000000,
    random_state: int = 42
) -> pd.DataFrame:

    rng = np.random.default_rng(random_state)

    timestamps = pd.date_range(
        start="2026-01-01",
        periods=n_samples,
        freq="min"
    )

    # Operating conditions
    operating_load = rng.uniform(40, 100, n_samples)

    # Normal sensor behaviour
    temperature = (
        35 + 0.35 * operating_load
        + rng.normal(0, 1.5, n_samples)
    )

    vibration = (
        1.5 + 0.035 * operating_load
        + rng.normal(0, 0.25, n_samples)
    )

    current = (
        2 + 0.065 * operating_load
        + rng.normal(0, 0.3, n_samples)
    )

    noise = (
        55 + 0.12 * operating_load
        + rng.normal(0, 1.5, n_samples)
    )

    scenario = np.full(n_samples, "normal", dtype=object)

    # Synthetic abnormal operating periods
    fault_start = int(n_samples * 0.60)
    fault_end = int(n_samples * 0.75)

    temperature[fault_start:fault_end] += rng.uniform(
        8, 14, fault_end - fault_start
    )

    scenario[fault_start:fault_end] = "high_temperature"

    vibration_start = int(n_samples * 0.80)
    vibration_end = int(n_samples * 0.90)

    vibration[vibration_start:vibration_end] += rng.uniform(
        2, 3, vibration_end - vibration_start
    )

    scenario[vibration_start:vibration_end] = "high_vibration"

    df = pd.DataFrame({
        "timestamp": timestamps,
        "load_pct": operating_load,
        "temperature_c": temperature,
        "vibration_mm_s": vibration,
        "current_a": current,
        "noise_db": noise,
        "scenario": scenario
    })

    df["is_abnormal"] = df["scenario"] != "normal"

    return df


if __name__ == "__main__":
    data = generate_motor_data()

    print(data.head())
    print("\nScenario distribution:")
    print(data["scenario"].value_counts())

    print("\nSensor statistics:")
    print(data.describe())
