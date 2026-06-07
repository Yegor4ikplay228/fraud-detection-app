import pandas as pd


class DatasetProfiler:
    """Builds a compact profile of tabular transaction data."""

    def profile(self, frame: pd.DataFrame) -> dict:
        return {
            "row_count": int(frame.shape[0]),
            "column_count": int(frame.shape[1]),
            "numeric_columns": frame.select_dtypes(include="number").columns.tolist(),
            "categorical_columns": frame.select_dtypes(exclude="number").columns.tolist(),
            "missing_values": frame.isna().sum().astype(int).to_dict(),
            "duplicates": int(frame.duplicated().sum()),
        }
