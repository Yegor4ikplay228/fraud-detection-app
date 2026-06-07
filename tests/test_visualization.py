from app.ui.visualization import (
    confusion_matrix_table,
    metrics_table,
    risk_component_means,
    risk_distribution,
    roc_curve_table,
)


def test_metrics_table_contains_core_metrics():
    metrics = {
        "accuracy": 0.9,
        "precision": 0.8,
        "recall": 0.7,
        "f1": 0.75,
        "roc_auc": 0.88,
    }
    table = metrics_table(metrics)
    assert set(table["metric"]) == {"Accuracy", "Precision", "Recall", "F1", "ROC-AUC"}
    assert table["value"].between(0, 1).all()


def test_confusion_matrix_table_shape():
    table = confusion_matrix_table({"confusion_matrix": [[3, 1], [2, 4]]})
    assert table.shape == (2, 2)
    assert int(table.iloc[1, 1]) == 4


def test_roc_curve_table_uses_expected_columns():
    table = roc_curve_table(
        {
            "roc_curve": [
                {"false_positive_rate": 0.0, "true_positive_rate": 0.0, "threshold": None},
                {"false_positive_rate": 0.1, "true_positive_rate": 0.8, "threshold": 0.7},
            ]
        }
    )
    assert {"false_positive_rate", "true_positive_rate", "threshold"}.issubset(table.columns)


def test_risk_visualization_tables(valid_frame):
    results = valid_frame.copy()
    results["ml_probability"] = 0.5
    results["transaction_risk"] = 0.4
    results["behavior_risk"] = 0.2
    results["context_risk"] = 0.3
    results["network_risk"] = 0.1
    results["aggregated_risk_probability"] = 0.38
    results["risk_score"] = [10, 25, 45, 65, 85, 95, 5, 55, 75, 35]

    component_table = risk_component_means(results)
    distribution_table = risk_distribution(results)

    assert not component_table.empty
    assert set(component_table.columns) == {"component", "mean_value"}
    assert int(distribution_table["count"].sum()) == len(results)
