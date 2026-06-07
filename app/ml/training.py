import pandas as pd
from sklearn.pipeline import Pipeline

from app.features.pipeline import FeaturePipeline, TrainTestSplitter
from app.ml.evaluation import ModelEvaluator
from app.ml.factory import ModelFactory


class ModelTrainer:
    """Trains an sklearn Pipeline and evaluates it strictly on a hold-out test set."""

    def _stratify_or_none(self, y: pd.Series):
        counts = y.value_counts()
        if y.nunique() > 1 and int(counts.min()) >= 2:
            return y
        return None

    def train(
        self,
        frame: pd.DataFrame,
        target_column: str = "is_fraud",
        algorithm: str = "random_forest",
        test_size: float = 0.3,
        random_state: int = 42,
    ) -> tuple[Pipeline, dict]:
        x = frame.drop(columns=[target_column])
        y = frame[target_column].astype(int)
        stratify = self._stratify_or_none(y)
        x_train, x_test, y_train, y_test = TrainTestSplitter().split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
        preprocessor = FeaturePipeline().build(frame, target_column)
        classifier = ModelFactory.create(algorithm, random_state)
        pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
        pipeline.fit(x_train, y_train)

        evaluator = ModelEvaluator()
        test_metrics = evaluator.evaluate(pipeline, x_test, y_test)
        train_metrics = evaluator.evaluate(pipeline, x_train, y_train)
        metrics = dict(test_metrics)
        metrics["train_metrics"] = train_metrics
        metrics["overfit_gap_f1"] = round(
            float(train_metrics.get("f1", 0.0) - test_metrics.get("f1", 0.0)), 4
        )
        metrics["overfit_gap_accuracy"] = round(
            float(train_metrics.get("accuracy", 0.0) - test_metrics.get("accuracy", 0.0)),
            4,
        )
        metrics["test_frame"] = x_test.copy()
        metrics["test_frame"][target_column] = y_test.values
        metrics["train_size"] = int(len(x_train))
        metrics["test_size"] = int(len(x_test))
        metrics["algorithm"] = algorithm
        return pipeline, metrics
