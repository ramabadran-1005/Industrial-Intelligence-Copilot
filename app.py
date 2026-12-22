
import streamlit as st
import plotly.express as px
from src.evaluation import evaluate_detector
import pandas as pd

from src.data_generator import generate_motor_data
from src.monitoring import (
    detect_anomalies,
    calculate_sensor_statistics,
    generate_health_summary
)
from src.assistant import answer_question


st.set_page_config(
    page_title="Industrial Intelligence Copilot",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Industrial Intelligence Copilot")
st.caption("Synthetic industrial motor condition monitoring")

# Generate data
df = generate_motor_data()
monitored = detect_anomalies(df)
summary = generate_health_summary(df)
evaluation = evaluate_detector(monitored)

# Detector evaluation
st.divider()
st.subheader("Anomaly Detection Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Precision",
    f"{evaluation['precision']:.2%}"
)

col2.metric(
    "Recall",
    f"{evaluation['recall']:.2%}"
)

col3.metric(
    "F1 Score",
    f"{evaluation['f1_score']:.2%}"
)

col4.metric(
    "Accuracy",
    f"{evaluation['accuracy']:.2%}"
)

st.subheader("Confusion Matrix")

confusion_data = pd.DataFrame(
    [
        [evaluation["true_negatives"], evaluation["false_positives"]],
        [evaluation["false_negatives"], evaluation["true_positives"]]
    ],
    index=["Actually Normal", "Actually Abnormal"],
    columns=["Predicted Normal", "Predicted Abnormal"]
)

st.dataframe(confusion_data, use_container_width=True)

st.caption(
    "Evaluation uses synthetic scenario labels. "
    "It does not establish real-world fault detection performance."
)


# Overview
st.subheader("Motor health overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Temperature",
    f"{summary['latest_temperature']} °C"
)

col2.metric(
    "Vibration",
    f"{summary['latest_vibration']} mm/s"
)

col3.metric(
    "Current",
    f"{summary['latest_current']} A"
)

col4.metric(
    "Threshold alerts",
    f"{summary['abnormal_percentage']}%"
)

st.divider()

# Sensor charts
st.subheader("Sensor monitoring")

sensor_options = {
    "Temperature": "temperature_c",
    "Vibration": "vibration_mm_s",
    "Current": "current_a",
    "Noise": "noise_db"
}

selected_sensor = st.selectbox(
    "Select sensor",
    list(sensor_options.keys())
)

column = sensor_options[selected_sensor]

fig = px.line(
    monitored,
    x="timestamp",
    y=column,
    title=f"{selected_sensor} over time"
)

fig.update_layout(
    height=400,
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

# Statistics
st.subheader("Sensor statistics")

st.dataframe(
    calculate_sensor_statistics(df),
    use_container_width=True
)

# Anomaly table
st.subheader("Threshold detection results")

alerts = monitored[monitored["detected_abnormal"]]

st.write(f"Detected {len(alerts)} threshold alerts.")

st.dataframe(
    alerts.tail(20),
    use_container_width=True
)

# Assistant
st.divider()
st.subheader("Industrial AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input(
    "Ask about your motor's sensor readings..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    response = answer_question(df, question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })


    st.rerun()


# ==========================================
# R&D EVIDENCE DASHBOARD
# ==========================================

import pandas as pd

from src.experiment_registry import (
    list_experiments,
    get_experiment_details,
    fingerprint_dataframe
)

st.divider()
st.title("Research & Development Evidence")

st.caption(
    "Experiment records, model results, da
    ta quality, "
    "robustness and deployment evidence."
)

tab_data, tab_models, tab_stats, tab_robust, tab_deploy, tab_reports = st.tabs([
    "Data",
    "Models",
    "Statistics",
    "Robustness",
    "Deployment",
    "Reports"
])


with tab_data:
    st.subheader("Dataset Profile")

    st.metric("Dataset observations", len(df))

    st.write("Dataset SHA-256 fingerprint")
    st.code(fingerprint_dataframe(df))

    st.write("Missing values")
    st.dataframe(
        df.isnull().sum().rename("missing_values").to_frame(),
        use_container_width=True
    )

    st.write("Descriptive statistics")
    st.dataframe(
        df.describe(include="all"),
        use_container_width=True
    )


with tab_models:
    st.subheader("Registered Experiments")

    experiments = list_experiments()

    if experiments:
        st.dataframe(
            pd.DataFrame(experiments),
            use_container_width=True
        )

        experiment_ids = [
            item["experiment_id"] for item in experiments
        ]

        selected_id = st.selectbox(
            "Inspect experiment",
            experiment_ids
        )

        details = get_experiment_details(selected_id)

        if details:
            st.write("Research hypothesis")
            st.write(details["hypothesis"])

            st.write("Model configuration")
            st.json(details["configuration"])

            st.write("Experimental protocol")
            st.json(details["protocol"])

            st.write("Recorded metrics")
            st.dataframe(
                pd.DataFrame(details["metrics"]),
                use_container_width=True
            )

            st.write("Artifacts")
            st.dataframe(
                pd.DataFrame(details["artifacts"]),
                use_container_width=True
            )

            st.write("Conclusion")
            st.write(details["conclusion"])

    else:
        st.info("No experiments registered yet.")


with tab_stats:
    st.subheader("Statistical Evidence")
    st.info(
        "Repeated-run statistics, confidence intervals "
        "and significance tests will be populated by "
        "future experiments."
    )


with tab_robust:
    st.subheader("Robustness Evidence")
    st.info(
        "Noise sensitivity, missing sensor tests, "
        "sensor drift and unseen operating-condition "
        "results will be populated by future experiments."
    )


with tab_deploy:
    st.subheader("Deployment Evidence")
    st.info(
        "Inference latency, memory usage, model size "
        "and throughput measurements will be populated "
        "by future benchmarks."
    )


with tab_reports:
    st.subheader("Research Reports")
    st.info(
        "Experiment protocols, technical reports, "
        "model cards and reproducibility records "
        "will be linked here."
    )
