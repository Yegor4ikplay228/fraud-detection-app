import pandas as pd

from app.scoring.indicators import RiskIndicatorExtractor
from app.scoring.risk import (
    AdaptiveRiskWeightEstimator,
    PartialRiskScores,
    RiskScoreCalculator,
    RiskWeights,
)


class TransactionClassifier:
    """Runs fraud prediction and computes adaptive multi-component risk scores."""

    def classify(
        self,
        model,
        frame: pd.DataFrame,
        target_column: str = "is_fraud",
        threshold: float = 0.5,
        weights: RiskWeights | None = None,
    ) -> pd.DataFrame:
        x = frame.drop(columns=[target_column], errors="ignore")
        if hasattr(model, "predict_proba"):
            ml_probabilities = model.predict_proba(x)[:, 1]
        else:
            ml_probabilities = model.predict(x)

        indicators = RiskIndicatorExtractor().extract(x)
        y_true = frame[target_column].astype(int) if target_column in frame.columns else None
        adaptive_weights = weights or AdaptiveRiskWeightEstimator().estimate(
            ml_probabilities, indicators, y_true
        )
        calculator = RiskScoreCalculator(adaptive_weights)
        results = []
        for idx, probability in enumerate(ml_probabilities):
            partial = indicators.iloc[idx]
            risk = calculator.calculate(
                PartialRiskScores(
                    ml=float(probability),
                    transaction=float(partial["transaction"]),
                    behavior=float(partial["behavior"]),
                    context=float(partial["context"]),
                    network=float(partial["network"]),
                ),
                threshold=threshold,
            )
            risk["source_row_index"] = int(frame.index[idx])
            risk["w_ml"] = round(adaptive_weights.ml, 4)
            risk["w_transaction"] = round(adaptive_weights.transaction, 4)
            risk["w_behavior"] = round(adaptive_weights.behavior, 4)
            risk["w_context"] = round(adaptive_weights.context, 4)
            risk["w_network"] = round(adaptive_weights.network, 4)
            if target_column in frame.columns:
                risk["actual_label"] = int(frame.iloc[idx][target_column])
            results.append(risk)
        result_frame = pd.DataFrame(results)
        return result_frame.sort_values("risk_score", ascending=False).reset_index(drop=True)
