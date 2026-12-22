
import pandas as pd


def evaluate_detector(df: pd.DataFrame) -> dict:
    """
    Compare threshold detector predictions with synthetic
    ground-truth labels.
    """

    if "is_abnormal" not in df.columns:
        raise ValueError("Missing ground-truth column: is_abnormal")

    if "detected_abnormal" not in df.columns:
        raise ValueError("Missing detector prediction: detected_abnormal")

    actual = df["is_abnormal"].astype(bool)
    predicted = df["detected_abnormal"].astype(bool)

    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    accuracy = (tp + tn) / len(df) if len(df) else 0.0

    return {
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4)
    }
