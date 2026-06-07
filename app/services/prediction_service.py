from pathlib import Path
import pandas as pd
from app.scoring.classifier import TransactionClassifier
from app.scoring.risk import RiskWeights


class PredictionService:
    def run_prediction(
        self,
        model,
        frame: pd.DataFrame,
        target_column: str = "is_fraud",
        threshold: float = 0.5,
        weights: RiskWeights | None = None,
    ) -> pd.DataFrame:
        return TransactionClassifier().classify(model, frame, target_column, threshold, weights)

    def export_results(self, results: pd.DataFrame, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(path, index=False)
        return path
