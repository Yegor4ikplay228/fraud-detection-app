from pathlib import Path
import pandas as pd


class DatasetLoader:
    """Loads transaction datasets from CSV/XLSX files."""

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

    def load(self, path: str | Path) -> pd.DataFrame:
        path = Path(path)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        return pd.read_excel(path)
