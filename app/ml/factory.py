from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression


class ModelFactory:
    """Creates regularized classifiers by stable string identifiers used in the UI and tests."""

    ALGORITHMS = [
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "hist_gradient_boosting",
        "dummy",
    ]

    @staticmethod
    def create(algorithm: str, random_state: int = 42):
        if algorithm == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=0.5,
                random_state=random_state,
            )
        if algorithm == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=5,
                min_samples_split=10,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        if algorithm == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=80,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=5,
                random_state=random_state,
            )
        if algorithm == "hist_gradient_boosting":
            return HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=0.1,
                early_stopping=True,
                random_state=random_state,
            )
        if algorithm == "dummy":
            return DummyClassifier(strategy="most_frequent")
        raise ValueError(f"Unsupported algorithm: {algorithm}")
