import pandas as pd
from app.ml.training import ModelTrainer


class ExperimentService:
    def train_model(
        self,
        frame: pd.DataFrame,
        target_column: str,
        algorithm: str,
        test_size: float,
        random_state: int,
    ):
        return ModelTrainer().train(frame, target_column, algorithm, test_size, random_state)
