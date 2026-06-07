from app.ml.training import ModelTrainer
from app.services.prediction_service import PredictionService


def test_full_prediction_pipeline(valid_frame):
    model, metrics = ModelTrainer().train(
        valid_frame,
        target_column="is_fraud",
        algorithm="random_forest",
        test_size=0.3,
        random_state=42,
    )
    results = PredictionService().run_prediction(model, valid_frame, "is_fraud", threshold=0.5)
    expected_columns = {
        "predicted_label",
        "ml_probability",
        "transaction_risk",
        "behavior_risk",
        "context_risk",
        "network_risk",
        "aggregated_risk_probability",
        "risk_score",
    }
    assert expected_columns.issubset(results.columns)
    assert len(results) == len(valid_frame)
    assert 0 <= results["risk_score"].min() <= results["risk_score"].max() <= 100
    assert "accuracy" in metrics
