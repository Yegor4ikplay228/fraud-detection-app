from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


@dataclass
class RiskWeights:
    ml: float = 0.55
    transaction: float = 0.20
    behavior: float = 0.10
    context: float = 0.10
    network: float = 0.05

    def validate(self) -> None:
        total = self.ml + self.transaction + self.behavior + self.context + self.network
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Risk weights must sum to 1.0")

    def as_dict(self) -> dict[str, float]:
        return {
            "ml": self.ml,
            "transaction": self.transaction,
            "behavior": self.behavior,
            "context": self.context,
            "network": self.network,
        }


@dataclass
class PartialRiskScores:
    ml: float
    transaction: float = 0.0
    behavior: float = 0.0
    context: float = 0.0
    network: float = 0.0


class AdaptiveRiskWeightEstimator:
    """Estimates risk weights from available component informativeness.

    If true labels are available, components that better separate fraud and non-fraud
    rows receive higher weights. If labels are unavailable, weights are derived from
    component availability and variability, then normalized to sum to 1.
    """

    BASE_WEIGHTS = RiskWeights()
    COMPONENTS = ["ml", "transaction", "behavior", "context", "network"]

    @staticmethod
    def _safe_series(values) -> pd.Series:
        series = pd.Series(values, dtype="float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return series.clip(0.0, 1.0)

    def _label_score(self, values: pd.Series, y_true: pd.Series | None) -> float:
        variability = float(values.std(ddof=0))
        nonzero_share = float((values > 0).mean())
        base_availability = 0.05 + variability + 0.25 * nonzero_share
        if y_true is None or y_true.nunique() < 2:
            return base_availability

        y = y_true.astype(int)
        pos_mean = float(values[y == 1].mean()) if (y == 1).any() else 0.0
        neg_mean = float(values[y == 0].mean()) if (y == 0).any() else 0.0
        separation = abs(pos_mean - neg_mean)
        auc_gain = 0.0
        try:
            auc = float(roc_auc_score(y, values))
            auc_gain = abs(auc - 0.5) * 2.0
        except ValueError:
            auc_gain = 0.0
        return 0.05 + base_availability + separation + auc_gain

    def estimate(
        self,
        ml_probabilities,
        indicators: pd.DataFrame,
        y_true: pd.Series | None = None,
    ) -> RiskWeights:
        components = {
            "ml": self._safe_series(ml_probabilities),
            "transaction": self._safe_series(indicators.get("transaction", 0.0)),
            "behavior": self._safe_series(indicators.get("behavior", 0.0)),
            "context": self._safe_series(indicators.get("context", 0.0)),
            "network": self._safe_series(indicators.get("network", 0.0)),
        }
        y = None if y_true is None else pd.Series(y_true).reset_index(drop=True)
        base = self.BASE_WEIGHTS.as_dict()
        raw_scores = {}
        for name, values in components.items():
            score = self._label_score(values.reset_index(drop=True), y)
            raw_scores[name] = max(1e-6, score * base[name])

        total = sum(raw_scores.values())
        normalized = {name: value / total for name, value in raw_scores.items()}
        weights = RiskWeights(
            ml=normalized["ml"],
            transaction=normalized["transaction"],
            behavior=normalized["behavior"],
            context=normalized["context"],
            network=normalized["network"],
        )
        weights.validate()
        return weights


class RiskScoreCalculator:
    """Aggregates ML, transaction, behavior, context and network risk components."""

    def __init__(self, weights: RiskWeights | None = None):
        self.weights = weights or RiskWeights()
        self.weights.validate()

    @staticmethod
    def _clip(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def calculate(self, scores: PartialRiskScores, threshold: float = 0.5) -> dict:
        ml = self._clip(scores.ml)
        transaction = self._clip(scores.transaction)
        behavior = self._clip(scores.behavior)
        context = self._clip(scores.context)
        network = self._clip(scores.network)

        aggregated_probability = (
            self.weights.ml * ml
            + self.weights.transaction * transaction
            + self.weights.behavior * behavior
            + self.weights.context * context
            + self.weights.network * network
        )
        risk_score = round(100.0 * aggregated_probability, 2)
        return {
            "predicted_label": int(aggregated_probability >= threshold),
            "ml_probability": round(ml, 4),
            "transaction_risk": round(transaction, 4),
            "behavior_risk": round(behavior, 4),
            "context_risk": round(context, 4),
            "network_risk": round(network, 4),
            "aggregated_risk_probability": round(aggregated_probability, 4),
            "risk_score": risk_score,
        }
