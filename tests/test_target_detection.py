import pandas as pd

from app.data.target_detection import detect_target_column


def test_detects_kaggle_credit_card_class_column():
    frame = pd.DataFrame(
        {
            "V1": [0.1, 0.2, 0.3, 0.4],
            "Amount": [10.0, 20.0, 30.0, 40.0],
            "Class": [0, 0, 1, 0],
        }
    )

    assert detect_target_column(frame) == "Class"


def test_detects_default_is_fraud_column():
    frame = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0],
            "is_fraud": [0, 1, 0],
        }
    )

    assert detect_target_column(frame) == "is_fraud"
