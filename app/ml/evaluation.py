from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class ModelEvaluator:
    """Computes binary classification metrics and compact visualization data."""

    def evaluate_predictions(self, y_true, y_pred, y_proba=None) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": None,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
            "roc_curve": [],
        }
        if y_proba is not None and len(set(y_true)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            fpr, tpr, thresholds = roc_curve(y_true, y_proba)
            metrics["roc_curve"] = [
                {
                    "false_positive_rate": float(fp),
                    "true_positive_rate": float(tp),
                    "threshold": None if np.isinf(thr) else float(thr),
                }
                for fp, tp, thr in zip(fpr, tpr, thresholds, strict=False)
            ]
        return metrics

    def evaluate(self, model, x_test, y_test) -> dict[str, Any]:
        y_pred = model.predict(x_test)
        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(x_test)[:, 1]
        return self.evaluate_predictions(y_test, y_pred, y_proba)
