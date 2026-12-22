import numpy as np
import pandas as pd


def generate_motor_data_v2(
    n_samples=100000,
    random_state=42,
    run_length=1000,
    fault_run_fraction=0.30
):
    rng = np.random.default_rng(random_state)

    n_runs = n_samples // run_length
    n_samples = n_runs * run_length

    load = rng.uniform(40, 100, n_samples)

    temperature = (
        35 + 0.35 * load + rng.normal(0, 1.5, n_samples)
    )

    vibration = (
        1.5 + 0.035 * load + rng.normal(0, 0.25, n_samples)
    )

    current = (
        2 + 0.065 * load + rng.normal(0, 0.3, n_samples)
    )

    noise = (
        55 + 0.12 * load + rng.normal(0, 1.5, n_samples)
    )

    scenario = np.full(n_samples, "normal", dtype=object)
    episode_id = np.full(n_samples, None, dtype=object)
    run_ids = np.repeat(
        [f"RUN_{i:04d}" for i in range(n_runs)],
        run_length
    )

    n_fault_runs = int(n_runs * fault_run_fraction)

    selected_runs = rng.choice(
        n_runs,
        size=n_fault_runs,
        replace=False
    )

    fault_types = [
        "high_temperature",
        "high_vibration",
        "high_current"
    ]

    timestamps = pd.date_range(
        "2026-01-01",
        periods=n_samples,
        freq="min"
    )

    episode_counter = 0

    for run_number in selected_runs:

        start = run_number * run_length
        end = start + run_length

        fault_type = rng.choice(fault_types)

        duration = int(rng.integers(15, 61))
        fault_start = int(
            rng.integers(start, end - duration + 1)
        )
        fault_end = fault_start + duration

        episode_counter += 1

        scenario[fault_start:fault_end] = fault_type

        episode_id[fault_start:fault_end] = (
            f"FAULT_{episode_counter:04d}"
        )

        if fault_type == "high_temperature":
            temperature[fault_start:fault_end] += rng.uniform(
                8, 14, duration
            )

        elif fault_type == "high_vibration":
            vibration[fault_start:fault_end] += rng.uniform(
                2, 3, duration
            )

        elif fault_type == "high_current":
            current[fault_start:fault_end] += rng.uniform(
                2, 3, duration
            )

    df = pd.DataFrame({
        "timestamp": timestamps,
        "run_id": run_ids,
        "episode_id": episode_id,
        "load_pct": load,
        "temperature_c": temperature,
        "vibration_mm_s": vibration,
        "current_a": current,
        "noise_db": noise,
        "scenario": scenario
    })

    df["is_abnormal"] = df["scenario"] != "normal"

    return df


if __name__ == "__main__":
    df = generate_motor_data_v2()

    print("DATASET V2")
    print("Rows:", len(df))

    print("\nSCENARIO DISTRIBUTION")
    print(df["scenario"].value_counts())

    print("\nFAULT EPISODES")
    print(
        df.dropna(subset=["episode_id"])
        .groupby("episode_id")
        .agg(
            run_id=("run_id", "first"),
            scenario=("scenario", "first"),
            duration=("scenario", "size")
        ).head(20)
    )

    print("\nLOAD DISTRIBUTION")
    print(
        pd.cut(
            df["load_pct"],
            bins=[40, 60, 80, 100],
            include_lowest=True
        ).value_counts()
    )

    print("\nCLASS DISTRIBUTION")
    print(df["is_abnormal"].value_counts())
