import json

from src.data_generator import generate_motor_data
from src.data_audit import audit_dataset, save_audit_report

from src.experiment_registry import (
    list_experiments,
    log_artifact
)


df = generate_motor_data()

report = audit_dataset(df)
report_path = save_audit_report(report)

print("\n========== DATASET AUDIT ==========")
print(json.dumps(report, indent=4))

print("\nAUDIT REPORT SAVED:")
print(report_path)

experiments = list_experiments()

if experiments:
    experiment_id = experiments[0]["experiment_id"]

    log_artifact(
        experiment_id=experiment_id,
        artifact_type="data_quality_audit",
        artifact_path=str(report_path),
        description="Automated dataset integrity and quality report"
    )

    print("\nAUDIT LINKED TO EXPERIMENT:")
    print(experiment_id)
else:
    print("\nNo experiment registered. Audit saved independently.")
