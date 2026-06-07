from pathlib import Path
from uuid import uuid4
import joblib


class ModelRegistry:
    """Stores and loads trained sklearn pipelines as joblib artifacts."""

    def __init__(self, storage_dir: str | Path):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def save(self, model, metadata: dict | None = None) -> str:
        model_id = str(uuid4())
        payload = {"model": model, "metadata": metadata or {}}
        joblib.dump(payload, self.storage_dir / f"{model_id}.joblib")
        return model_id

    def load(self, model_id: str):
        payload = joblib.load(self.storage_dir / f"{model_id}.joblib")
        return payload["model"]
