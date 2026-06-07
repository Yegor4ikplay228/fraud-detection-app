from app.ml.training import ModelTrainer
from app.services.prediction_service import PredictionService
import pandas as pd


def test_export_predictions_to_csv(valid_frame, tmp_path):
    model, _ = ModelTrainer().train(valid_frame, "is_fraud", "dummy", 0.3, 42)
    results = PredictionService().run_prediction(model, valid_frame, "is_fraud")
    export_path = PredictionService().export_results(results, tmp_path / "results.csv")
    assert export_path.exists()
    loaded = pd.read_csv(export_path)
    assert "risk_score" in loaded.columns
    assert "predicted_label" in loaded.columns
