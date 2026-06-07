import pandas as pd
from app.scoring.indicators import RiskIndicatorExtractor


def test_indicator_extractor_handles_missing_optional_columns():
    frame = pd.DataFrame({"amount": [10, 1000]})
    indicators = RiskIndicatorExtractor().extract(frame)
    assert list(indicators.columns) == ["transaction", "behavior", "context", "network"]
    assert len(indicators) == 2


def test_high_amount_increases_transaction_risk():
    frame = pd.DataFrame({"amount": [10, 1000]})
    indicators = RiskIndicatorExtractor().extract(frame)
    assert indicators.loc[1, "transaction"] > indicators.loc[0, "transaction"]
