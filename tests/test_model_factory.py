import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from app.ml.factory import ModelFactory


def test_model_factory_creates_supported_classifiers():
    assert isinstance(ModelFactory.create("logistic_regression"), LogisticRegression)
    assert isinstance(ModelFactory.create("random_forest"), RandomForestClassifier)
    assert isinstance(ModelFactory.create("gradient_boosting"), GradientBoostingClassifier)
    assert isinstance(ModelFactory.create("hist_gradient_boosting"), HistGradientBoostingClassifier)
    assert isinstance(ModelFactory.create("dummy"), DummyClassifier)


def test_model_factory_rejects_unknown_algorithm():
    with pytest.raises(ValueError):
        ModelFactory.create("unknown")
