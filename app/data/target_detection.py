from __future__ import annotations

import pandas as pd

DEFAULT_TARGET_CANDIDATES = [
    "is_fraud",
    "Class",
    "class",
    "isFraud",
    "is_fraudulent",
    "fraud",
    "fraud_label",
    "label",
    "target",
]


def is_binary_target(series: pd.Series) -> bool:
    """Return True when a column can be used as a binary target."""
    values = set(series.dropna().unique().tolist())
    return len(values) >= 2 and values.issubset({0, 1, False, True})


def detect_target_column(
    frame: pd.DataFrame,
    candidates: list[str] | None = None,
    fallback_to_binary: bool = True,
) -> str | None:
    """Detect the most likely binary target column for fraud datasets.

    Priority:
    1. Common fraud-target names, including Kaggle Credit Card Fraud column "Class".
    2. First binary column, when no named candidate exists.
    """
    if frame.empty:
        return None

    candidates = candidates or DEFAULT_TARGET_CANDIDATES
    columns = list(frame.columns)
    lower_to_original = {str(column).lower(): column for column in columns}

    for candidate in candidates:
        if candidate in frame.columns and is_binary_target(frame[candidate]):
            return candidate
        original = lower_to_original.get(candidate.lower())
        if original is not None and is_binary_target(frame[original]):
            return str(original)

    if fallback_to_binary:
        for column in columns:
            if is_binary_target(frame[column]):
                return str(column)

    return None
