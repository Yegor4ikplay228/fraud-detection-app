from pathlib import Path
from app.data.loaders import DatasetLoader
from app.data.profiling import DatasetProfiler
from app.data.validators import DatasetValidator, ValidationResult


class DatasetService:
    def __init__(self):
        self.loader = DatasetLoader()
        self.validator = DatasetValidator()
        self.profiler = DatasetProfiler()

    def load_validate_profile(self, path: str | Path, target_column: str = "is_fraud"):
        frame = self.loader.load(path)
        validation: ValidationResult = self.validator.validate(frame, target_column)
        profile = self.profiler.profile(frame)
        return frame, validation, profile
