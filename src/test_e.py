
from src.data_generator import generate_motor_data
from src.monitoring import detect_anomalies
from src.evaluation import evaluate_detector

df = generate_motor_data()
monitored = detect_anomalies(df)

results = evaluate_detector(monitored)

print("\nDETECTOR EVALUATION")

for metric, value in results.items():
    print(f"{metric}: {value}")
