from app.ml.evaluation import ModelEvaluator


def test_model_evaluator_controlled_values():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]
    metrics = ModelEvaluator().evaluate_predictions(y_true, y_pred, [0.9, 0.4, 0.6, 0.1])
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert 0.0 <= metrics["roc_auc"] <= 1.0
