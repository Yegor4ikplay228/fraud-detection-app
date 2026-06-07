import pandas as pd
import pytest


@pytest.fixture
def valid_frame():
    return pd.DataFrame(
        {
            "amount": [100.0, 2500.0, 25.0, 800.0, 1200.0, 45.0, 3000.0, 60.0, 15.0, 900.0],
            "merchant_category": [
                "grocery",
                "transfer",
                "grocery",
                "electronics",
                "cash_out",
                "grocery",
                "transfer",
                "travel",
                "grocery",
                "electronics",
            ],
            "country": ["UA", "UA", "UA", "PL", "UA", "UA", "DE", "UA", "UA", "CZ"],
            "hour": [12, 2, 18, 20, 3, 15, 1, 9, 11, 23],
            "device_type": [
                "mobile",
                "desktop",
                "mobile",
                "mobile",
                "desktop",
                "tablet",
                "desktop",
                "mobile",
                "mobile",
                "desktop",
            ],
            "payment_channel": [
                "card_present",
                "bank_transfer",
                "card_present",
                "card_online",
                "bank_transfer",
                "card_present",
                "bank_transfer",
                "card_online",
                "card_present",
                "card_online",
            ],
            "account_age_days": [300, 10, 500, 200, 8, 900, 2, 300, 1000, 50],
            "new_device": [False, True, False, False, True, False, True, False, False, True],
            "geo_mismatch": [False, True, False, False, True, False, True, False, False, False],
            "new_beneficiary": [False, True, False, False, True, False, True, False, False, False],
            "is_fraud": [0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
        }
    )
