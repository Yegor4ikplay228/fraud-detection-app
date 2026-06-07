from __future__ import annotations

import pandas as pd

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}


WEIGHT_COLUMNS = ["w_ml", "w_transaction", "w_behavior", "w_context", "w_network"]


def metrics_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for key, label in METRIC_LABELS.items():
        value = metrics.get(key)
        if value is not None:
            rows.append({"metric": label, "value": float(value)})
    return pd.DataFrame(rows)


def confusion_matrix_table(metrics: dict) -> pd.DataFrame:
    matrix = metrics.get("confusion_matrix") or [[0, 0], [0, 0]]
    return pd.DataFrame(
        matrix,
        index=["Факт: легітимна", "Факт: шахрайська"],
        columns=["Прогноз: легітимна", "Прогноз: шахрайська"],
    )


def roc_curve_table(metrics: dict) -> pd.DataFrame:
    curve = metrics.get("roc_curve") or []
    if not curve:
        return pd.DataFrame(columns=["false_positive_rate", "true_positive_rate", "threshold"])
    return pd.DataFrame(curve)


def prediction_test_set_view(results: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "source_row_index",
        "actual_label",
        "predicted_label",
        "ml_probability",
        "aggregated_risk_probability",
        "risk_score",
        "transaction_risk",
        "behavior_risk",
        "context_risk",
        "network_risk",
    ]
    available = [column for column in preferred if column in results.columns]
    return results[available].copy()


def misclassification_table(results: pd.DataFrame) -> pd.DataFrame:
    if not {"actual_label", "predicted_label"}.issubset(results.columns):
        return pd.DataFrame()
    errors = results[results["actual_label"] != results["predicted_label"]]
    return prediction_test_set_view(errors)


def adaptive_weight_profile(results: pd.DataFrame) -> pd.DataFrame:
    available = [column for column in WEIGHT_COLUMNS if column in results.columns]
    if not available or results.empty:
        return pd.DataFrame(columns=["component", "weight"])
    row = results[available].iloc[0]
    labels = {
        "w_ml": "модельний",
        "w_transaction": "транзакційний",
        "w_behavior": "поведінковий",
        "w_context": "контекстний",
        "w_network": "мережевий",
    }
    return pd.DataFrame(
        [{"component": labels[column], "weight": float(row[column])} for column in available]
    )


def overfit_summary(metrics: dict) -> pd.DataFrame:
    train = metrics.get("train_metrics") or {}
    rows = []
    for key, label in METRIC_LABELS.items():
        test_value = metrics.get(key)
        train_value = train.get(key)
        if test_value is not None and train_value is not None:
            rows.append(
                {
                    "metric": label,
                    "train": float(train_value),
                    "test": float(test_value),
                    "gap": float(train_value) - float(test_value),
                }
            )
    return pd.DataFrame(rows)


def risk_component_means(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "ml_probability",
        "transaction_risk",
        "behavior_risk",
        "context_risk",
        "network_risk",
        "aggregated_risk_probability",
    ]
    available = [column for column in columns if column in results.columns]
    if not available:
        return pd.DataFrame(columns=["component", "mean_value"])
    return results[available].mean().rename_axis("component").reset_index(name="mean_value")


def risk_distribution(results: pd.DataFrame) -> pd.DataFrame:
    if "risk_score" not in results.columns:
        return pd.DataFrame(columns=["risk_band", "count"])
    bins = [0, 20, 40, 60, 80, 100]
    labels = ["0-20", "21-40", "41-60", "61-80", "81-100"]
    bands = pd.cut(results["risk_score"], bins=bins, labels=labels, include_lowest=True)
    counts = bands.value_counts(sort=False).rename_axis("risk_band").reset_index(name="count")
    return counts
