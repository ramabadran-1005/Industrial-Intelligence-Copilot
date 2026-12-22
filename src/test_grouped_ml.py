import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.data_generator_v2 import generate_motor_data_v2
from src.experiment_registry import (
    fingerprint_dataframe,
    create_experiment,
    log_metrics,
    log_artifact
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results" / "grouped_ml"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "motor_dataset_v2.csv"

SEED = 42

print("\n========== GROUPED ML RESEARCH ==========")

# 1. Generate or load canonical dataset
if DATASET_PATH.exists():
    df = pd.read_csv(DATASET_PATH, parse_dates=["timestamp"])
    print("Loaded existing dataset:", DATASET_PATH)
else:
    df = generate_motor_data_v2(random_state=SEED)
    df.to_csv(DATASET_PATH, index=False)
    print("Generated and saved canonical Dataset V2.")

required = [
    "run_id", "load_pct", "temperature_c",
    "vibration_mm_s", "current_a", "noise_db",
    "is_abnormal"
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["is_abnormal"].nunique() != 2:
    raise ValueError("Dataset must contain both classes.")

dataset_hash = fingerprint_dataframe(df)

print("\nDATASET")
print("Rows:", len(df))
print("Runs:", df["run_id"].nunique())
print("Abnormal samples:", int(df["is_abnormal"].sum()))
print("Dataset SHA256:", dataset_hash)

# 2. Split entire runs, not individual rows
run_labels = (
    df.groupby("run_id")["is_abnormal"]
    .max()
)

all_runs = run_labels.index.to_numpy()

train_runs, test_runs = train_test_split(
    all_runs,
    test_size=0.30,
    random_state=SEED,
    stratify=run_labels.to_numpy()
)

train_df = df[df["run_id"].isin(train_runs)].copy()
test_df = df[df["run_id"].isin(test_runs)].copy()

assert set(train_runs).isdisjoint(set(test_runs))

y_train = train_df["is_abnormal"].astype(int)
y_test = test_df["is_abnormal"].astype(int)

print("\nGROUPED SPLIT")
print("Training runs:", len(train_runs))
print("Testing runs:", len(test_runs))
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Training abnormal:", int(y_train.sum()))
print("Testing abnormal:", int(y_test.sum()))

if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError("Both splits must contain both classes.")

# 3. Define two feature sets
sensor_features = [
    "temperature_c",
    "vibration_mm_s",
    "current_a",
    "noise_db"
]

feature_sets = {
    "sensor_only": sensor_features,
    "sensor_plus_load": sensor_features + ["load_pct"]
}

# 4. Train and evaluate models
all_metrics = {}
all_importance = []

for model_name, features in feature_sets.items():

    print(f"\n========== {model_name.upper()} ==========")

    X_train = train_df[features]
    X_test = test_df[features]

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test, probabilities
        )
    }

    all_metrics[model_name] = metrics

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_abnormal"],
        columns=["predicted_normal", "predicted_abnormal"]
    )

    matrix_df.to_csv(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
    )

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
        "model": model_name
    })

    all_importance.append(importance)

    joblib.dump(
        model,
        OUTPUT_DIR / f"{model_name}_model.joblib"
    )

importance_df = pd.concat(all_importance, ignore_index=True)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# 5. Save experiment evidence
split_manifest = {
    "random_seed": SEED,
    "train_runs": train_runs.tolist(),
    "test_runs": test_runs.tolist(),
    "train_rows": len(train_df),
    "test_rows": len(test_df),
    "train_abnormal": int(y_train.sum()),
    "test_abnormal": int(y_test.sum())
}

with open(OUTPUT_DIR / "split_manifest.json", "w") as f:
    json.dump(split_manifest, f, indent=4)

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=4)

# 6. Register experiment in existing SQLite database
experiment_id = create_experiment(
    experiment_name="Grouped Random Forest Baseline V1",
    hypothesis=(
        "Adding operating load improves fault detection "
        "on previously unseen machine runs."
    ),
    dataset_name="Industrial Motor Dataset V2",
    dataset_hash=dataset_hash,
    model_name="RandomForestClassifier",
    configuration={
        "n_estimators": 300,
        "class_weight": "balanced",
        "random_state": SEED,
        "feature_sets": feature_sets
    },
    protocol={
        "split_method": "Stratified run-level holdout",
        "test_size": 0.30,
        "group_column": "run_id",
        "stratification": "Run-level abnormal presence",
        "prediction_threshold": 0.5,
        "seed": SEED
    },
    conclusion="Baseline experiment completed. Compare both feature sets."
)

for model_name, metrics in all_metrics.items():
    log_metrics(
        experiment_id,
        {f"{model_name}_{k}": v for k, v in metrics.items()}
    )

for artifact_type, path in [
    ("dataset", DATASET_PATH),
    ("metrics", OUTPUT_DIR / "metrics.json"),
    ("split_manifest", OUTPUT_DIR / "split_manifest.json"),
    ("feature_importance", OUTPUT_DIR / "feature_importance.csv"),
    ("confusion_matrix_sensor_only",
     OUTPUT_DIR / "sensor_only_confusion_matrix.csv"),
    ("confusion_matrix_sensor_plus_load",
     OUTPUT_DIR / "sensor_plus_load_confusion_matrix.csv"),
    ("model_sensor_only", OUTPUT_DIR / "sensor_only_model.joblib"),
    ("model_sensor_plus_load", OUTPUT_DIR / "sensor_plus_load_model.joblib")
]:
    log_artifact(
        experiment_id,
        artifact_type,
        str(path.resolve()),
        f"Grouped ML research evidence: {artifact_type}"
    )

print("\n========== EXPERIMENT COMPLETED ==========")
print("EXPERIMENT ID:", experiment_id)
print("DATABASE:", ROOT / "data" / "experiments.db")
print("EVIDENCE:", OUTPUT_DIR)

print("\nMODEL COMPARISON")
print(pd.DataFrame(all_metrics).T)
