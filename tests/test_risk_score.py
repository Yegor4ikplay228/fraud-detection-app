import pytest
from app.scoring.risk import PartialRiskScores, RiskScoreCalculator, RiskWeights


def test_valid_risk_weights():
    RiskWeights(0.55, 0.20, 0.10, 0.10, 0.05).validate()


def test_invalid_risk_weights_raise_error():
    with pytest.raises(ValueError):
        RiskWeights(0.60, 0.20, 0.10, 0.10, 0.10).validate()


def test_risk_score_range_and_columns():
    result = RiskScoreCalculator().calculate(PartialRiskScores(ml=0.8, transaction=0.5))
    assert 0 <= result["risk_score"] <= 100
    assert "aggregated_risk_probability" in result
    assert "ml_probability" in result


def test_higher_ml_probability_increases_risk_score():
    calc = RiskScoreCalculator()
    low = calc.calculate(PartialRiskScores(ml=0.2))
    high = calc.calculate(PartialRiskScores(ml=0.8))
    assert high["risk_score"] > low["risk_score"]


def test_risk_components_are_clipped():
    result = RiskScoreCalculator().calculate(PartialRiskScores(ml=2.0, transaction=-1.0))
    assert result["ml_probability"] == 1.0
    assert result["transaction_risk"] == 0.0


def test_threshold_decision():
    calc = RiskScoreCalculator(RiskWeights(1.0, 0.0, 0.0, 0.0, 0.0))
    assert calc.calculate(PartialRiskScores(ml=0.6), threshold=0.5)["predicted_label"] == 1
    assert calc.calculate(PartialRiskScores(ml=0.4), threshold=0.5)["predicted_label"] == 0
