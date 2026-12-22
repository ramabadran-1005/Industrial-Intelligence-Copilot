import hashlib
import json
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "experiments.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialise_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                experiment_name TEXT NOT NULL,
                hypothesis TEXT,
                dataset_name TEXT,
                dataset_hash TEXT,
                model_name TEXT,
                configuration TEXT,
                protocol TEXT,
                status TEXT NOT NULL,
                conclusion TEXT,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                data_split TEXT,
                FOREIGN KEY (experiment_id)
                    REFERENCES experiments(experiment_id)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS artifacts (
                artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                description TEXT,
                FOREIGN KEY (experiment_id)
                    REFERENCES experiments(experiment_id)
            )
        """)


def fingerprint_dataframe(df: pd.DataFrame) -> str:
    csv_content = df.to_csv(
        index=False,
        date_format="%Y-%m-%dT%H:%M:%S"
    )
    return hashlib.sha256(
        csv_content.encode("utf-8")
    ).hexdigest()


def create_experiment(
    experiment_name,
    hypothesis,
    dataset_name,
    dataset_hash,
    model_name,
    configuration,
    protocol,
    status="completed",
    conclusion=""
):
    experiment_id = (
        "EXP-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid.uuid4().hex[:6]
    )

    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO experiments (
                experiment_id,
                experiment_name,
                hypothesis,
                dataset_name,
                dataset_hash,
                model_name,
                configuration,
                protocol,
                status,
                conclusion,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            experiment_id,
            experiment_name,
            hypothesis,
            dataset_name,
            dataset_hash,
            model_name,
            json.dumps(configuration, default=str),
            json.dumps(protocol, default=str),
            status,
            conclusion,
            created_at
        ))

    return experiment_id


def log_metrics(experiment_id, metrics, data_split="test"):
    with get_connection() as connection:
        for metric_name, metric_value in metrics.items():
            connection.execute("""
                INSERT INTO metrics (
                    experiment_id,
                    metric_name,
                    metric_value,
                    data_split
                )
                VALUES (?, ?, ?, ?)
            """, (
                experiment_id,
                metric_name,
                float(metric_value),
                data_split
            ))


def log_artifact(
    experiment_id,
    artifact_type,
    artifact_path,
    description=""
):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO artifacts (
                experiment_id,
                artifact_type,
                artifact_path,
                description
            )
            VALUES (?, ?, ?, ?)
        """, (
            experiment_id,
            artifact_type,
            artifact_path,
            description
        ))


def list_experiments():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                experiment_id,
                experiment_name,
                model_name,
                dataset_name,
                status,
                created_at,
                conclusion
            FROM experiments
            ORDER BY created_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_experiment_details(experiment_id):
    with get_connection() as connection:
        experiment = connection.execute("""
            SELECT *
            FROM experiments
            WHERE experiment_id = ?
        """, (experiment_id,)).fetchone()

        if experiment is None:
            return None

        metrics = connection.execute("""
            SELECT metric_name, metric_value, data_split
            FROM metrics
            WHERE experiment_id = ?
        """, (experiment_id,)).fetchall()

        artifacts = connection.execute("""
            SELECT artifact_type, artifact_path, description
            FROM artifacts
            WHERE experiment_id = ?
        """, (experiment_id,)).fetchall()

    result = dict(experiment)
    result["configuration"] = json.loads(result["configuration"])
    result["protocol"] = json.loads(result["protocol"])
    result["metrics"] = [dict(row) for row in metrics]
    result["artifacts"] = [dict(row) for row in artifacts]

    return result


initialise_database()
