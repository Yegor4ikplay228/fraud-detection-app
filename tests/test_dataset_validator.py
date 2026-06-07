import pandas as pd
from app.data.validators import DatasetValidator


def test_valid_dataset_passes(valid_frame):
    result = DatasetValidator().validate(valid_frame, "is_fraud")
    assert result.is_valid
    assert result.errors == []


def test_missing_target_fails(valid_frame):
    frame = valid_frame.drop(columns=["is_fraud"])
    result = DatasetValidator().validate(frame, "is_fraud")
    assert not result.is_valid
    assert any("missing" in error.lower() for error in result.errors)


def test_non_binary_target_fails(valid_frame):
    frame = valid_frame.copy()
    frame.loc[0, "is_fraud"] = 2
    result = DatasetValidator().validate(frame, "is_fraud")
    assert not result.is_valid


def test_duplicates_are_warnings(valid_frame):
    frame = pd.concat([valid_frame, valid_frame.iloc[[0]]], ignore_index=True)
    result = DatasetValidator().validate(frame, "is_fraud")
    assert result.is_valid
    assert any("duplicated" in warning.lower() for warning in result.warnings)
