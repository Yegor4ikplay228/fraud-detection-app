import pandas as pd

from app.scoring.risk import AdaptiveRiskWeightEstimator, RiskWeights
from app.ui.visualization import (
    adaptive_weight_profile,
    misclassification_table,
    overfit_summary,
    prediction_test_set_view,
)


def test_adaptive_weights_sum_to_one(valid_frame):
    indicators = pd.DataFrame(
        {
            "transaction": [0.1, 0.8, 0.2, 0.4, 0.7, 0.1, 0.9, 0.3, 0.2, 0.6],
            "behavior": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            "context": [0.1, 0.8, 0.1, 0.2, 0.9, 0.1, 0.9, 0.2, 0.1, 0.3],
            "network": [0.0, 0.6, 0.0, 0.0, 0.6, 0.0, 0.6, 0.0, 0.0, 0.0],
        }
    )
    weights = AdaptiveRiskWeightEstimator().estimate(
        ml_probabilities=[0.1, 0.9, 0.2, 0.3, 0.8, 0.1, 0.95, 0.2, 0.1, 0.7],
        indicators=indicators,
        y_true=valid_frame["is_fraud"],
    )
    assert isinstance(weights, RiskWeights)
    assert abs(sum(weights.as_dict().values()) - 1.0) < 1e-6
    assert all(0 <= value <= 1 for value in weights.as_dict().values())


def test_prediction_visual_tables_focus_on_test_labels(valid_frame):
    results = valid_frame[["is_fraud"]].copy().rename(columns={"is_fraud": "actual_label"})
    results["source_row_index"] = range(len(results))
    results["predicted_label"] = results["actual_label"]
    results.loc[0, "predicted_label"] = 1 - int(results.loc[0, "actual_label"])
    results["ml_probability"] = 0.5
    results["aggregated_risk_probability"] = 0.5
    results["risk_score"] = 50.0
    results["transaction_risk"] = 0.2
    results["behavior_risk"] = 0.1
    results["context_risk"] = 0.1
    results["network_risk"] = 0.0
    results["w_ml"] = 0.6
    results["w_transaction"] = 0.2
    results["w_behavior"] = 0.1
    results["w_context"] = 0.05
    results["w_network"] = 0.05

    view = prediction_test_set_view(results)
    errors = misclassification_table(results)
    weights = adaptive_weight_profile(results)

    assert {"actual_label", "predicted_label", "risk_score"}.issubset(view.columns)
    assert len(errors) == 1
    assert abs(weights["weight"].sum() - 1.0) < 1e-6


def test_overfit_summary_contains_train_test_gap():
    summary = overfit_summary(
        {
            "accuracy": 0.8,
            "precision": 0.7,
            "recall": 0.6,
            "f1": 0.65,
            "roc_auc": 0.75,
            "train_metrics": {
                "accuracy": 0.95,
                "precision": 0.9,
                "recall": 0.9,
                "f1": 0.9,
                "roc_auc": 0.95,
            },
        }
    )
    assert {"metric", "train", "test", "gap"}.issubset(summary.columns)
    assert summary["gap"].max() > 0
