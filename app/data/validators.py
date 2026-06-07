from dataclasses import dataclass, field
import pandas as pd


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class DatasetValidator:
    """Validates core assumptions for binary fraud classification."""

    def validate(self, frame: pd.DataFrame, target_column: str = "is_fraud") -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []

        if frame is None or frame.empty:
            errors.append("Dataset is empty.")
            return ValidationResult(False, errors, warnings)

        if target_column not in frame.columns:
            errors.append(f"Target column '{target_column}' is missing.")
        else:
            target = frame[target_column].dropna().unique().tolist()
            target_values = set(target)
            if not target_values.issubset({0, 1, False, True}):
                errors.append("Target column must be binary and contain only 0/1 values.")
            if len(target_values) < 2:
                warnings.append(
                    "Target column contains only one class; model training may be impossible."
                )

        duplicate_count = int(frame.duplicated().sum())
        if duplicate_count:
            warnings.append(f"Dataset contains {duplicate_count} duplicated rows.")

        missing = frame.isna().sum()
        missing_cols = missing[missing > 0]
        for column, count in missing_cols.items():
            warnings.append(f"Column '{column}' contains {int(count)} missing values.")

        return ValidationResult(is_valid=not errors, errors=errors, warnings=warnings)
