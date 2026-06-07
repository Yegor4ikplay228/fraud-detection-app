import pandas as pd
from app.features.pipeline import FeaturePipeline


def test_feature_pipeline_handles_mixed_missing_values(valid_frame):
    frame = valid_frame.copy()
    frame.loc[0, "amount"] = None
    frame.loc[1, "device_type"] = None
    transformer = FeaturePipeline().build(frame, "is_fraud")
    transformed = transformer.fit_transform(frame.drop(columns=["is_fraud"]))
    assert transformed.shape[0] == len(frame)


def test_feature_pipeline_handles_only_numeric():
    frame = pd.DataFrame({"amount": [1, 2, 3, 4], "hour": [1, 2, 3, 4], "is_fraud": [0, 0, 1, 1]})
    transformer = FeaturePipeline().build(frame, "is_fraud")
    transformed = transformer.fit_transform(frame.drop(columns=["is_fraud"]))
    assert transformed.shape[0] == 4


def test_feature_pipeline_handles_only_categorical():
    frame = pd.DataFrame(
        {
            "country": ["UA", "PL", "UA", "DE"],
            "device_type": ["m", "d", "m", "t"],
            "is_fraud": [0, 0, 1, 1],
        }
    )
    transformer = FeaturePipeline().build(frame, "is_fraud")
    transformed = transformer.fit_transform(frame.drop(columns=["is_fraud"]))
    assert transformed.shape[0] == 4
