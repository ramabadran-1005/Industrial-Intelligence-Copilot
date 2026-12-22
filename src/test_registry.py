from src.data_generator import generate_motor_data
from src.monitoring import detect_anomalies
from src.evaluation import evaluate_detector

from src.experiment_registry import (
    fingerprint_dataframe,
    create_experiment,
    log_metrics,
    list_experiments,
    get_experiment_details
)


df = generate_motor_data()
monitored = detect_anomalies(df)
metrics = evaluate_detector(monitored)

dataset_hash = fingerprint_dataframe(df)

experiment_id = create_experiment(
    experiment_name="Threshold Detector Baseline",
    hypothesis=(
        "Fixed sensor thresholds can identify "
        "the injected abnormal scenarios."
    ),
    dataset_name="Synthetic Motor Dataset v1",
    dataset_hash=dataset_hash,
    model_name="Rule-Based Threshold Detector",
    configuration={
        "temperature_threshold": 75.0,
        "vibration_threshold": 4.5,
        "current_threshold": 10.0,
        "noise_threshold": 75.0
    },
    protocol={
        "data_type": "synthetic",
        "evaluation_type": "in-sample scenario comparison",
        "random_seed": 42,
        "ground_truth": "is_abnormal",
        "prediction": "detected_abnormal",
        "limitation": (
            "Not an independent test set. "
            "Does not establish real-world performance."
        )
    },
    status="completed",
    conclusion="Initial baseline recorded. Further validation required."
)

log_metrics(
    experiment_id,
    metrics,
    data_split="synthetic_full_dataset"
)

print("\nREGISTERED EXPERIMENT:", experiment_id)

print("\nMETRICS")
for name, value in metrics.items():
    print(f"{name}: {value}")

print("\nALL EXPERIMENTS")
for experiment in list_experiments():
    print(experiment)

print("\nFULL EXPERIMENT DETAILS")
print(get_experiment_details(experiment_id))
