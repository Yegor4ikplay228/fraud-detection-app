from pathlib import Path
import math
import random

import pandas as pd

MERCHANTS = ["grocery", "electronics", "travel", "transfer", "cash_out", "fuel", "restaurant"]
COUNTRIES = ["UA", "PL", "DE", "CZ", "RO"]
DEVICES = ["mobile", "desktop", "tablet"]
CHANNELS = ["card_present", "card_online", "bank_transfer"]


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def generate(path: str | Path, rows: int = 600, seed: int = 42) -> None:
    """Generate a noisy non-perfect fraud dataset for demos and tests.

    The label is deliberately probabilistic, not rule-deterministic, so hold-out
    metrics should not become trivially equal to 1.0 on the bundled sample.
    """

    random.seed(seed)
    records = []
    for i in range(rows):
        amount = round(random.lognormvariate(5.2, 1.0), 2)
        hour = random.randint(0, 23)
        merchant_category = random.choices(
            MERCHANTS,
            weights=[0.30, 0.18, 0.12, 0.14, 0.08, 0.10, 0.08],
            k=1,
        )[0]
        device_type = random.choices(DEVICES, weights=[0.65, 0.27, 0.08], k=1)[0]
        payment_channel = random.choices(CHANNELS, weights=[0.52, 0.32, 0.16], k=1)[0]
        country = random.choices(COUNTRIES, weights=[0.72, 0.08, 0.08, 0.06, 0.06], k=1)[0]
        account_age_days = random.randint(1, 1500)
        new_device = random.random() < 0.12
        geo_mismatch = random.random() < 0.08
        new_beneficiary = random.random() < 0.10
        login_to_payment_seconds = int(random.expovariate(1 / 300))
        transfer_chain_flag = random.random() < 0.05

        log_amount = math.log1p(amount)
        linear_score = -3.3
        linear_score += 0.32 * max(0.0, log_amount - 5.8)
        linear_score += 0.75 if merchant_category in {"transfer", "cash_out"} else 0.0
        linear_score += 0.55 if payment_channel in {"card_online", "bank_transfer"} else 0.0
        linear_score += 0.65 if hour <= 5 else 0.0
        linear_score += 0.90 if new_device else 0.0
        linear_score += 1.10 if geo_mismatch else 0.0
        linear_score += 0.75 if new_beneficiary else 0.0
        linear_score += 0.45 if login_to_payment_seconds < 60 else 0.0
        linear_score += 0.60 if transfer_chain_flag else 0.0
        linear_score += random.gauss(0.0, 0.9)

        fraud_probability = sigmoid(linear_score)
        is_fraud = int(random.random() < fraud_probability)

        records.append(
            {
                "amount": amount,
                "merchant_category": merchant_category,
                "country": country,
                "hour": hour,
                "device_type": device_type,
                "payment_channel": payment_channel,
                "account_age_days": account_age_days,
                "new_device": new_device,
                "geo_mismatch": geo_mismatch,
                "new_beneficiary": new_beneficiary,
                "login_to_payment_seconds": login_to_payment_seconds,
                "transfer_chain_flag": transfer_chain_flag,
                "is_fraud": is_fraud,
            }
        )
    frame = pd.DataFrame(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    generate("data/samples/sample_transactions.csv")
