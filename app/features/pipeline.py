import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _prepare_categorical_features(values):
    """Convert categorical data to strings and replace missing values.

    This avoids SimpleImputer(strategy="most_frequent") failures on mixed
    object/string columns in recent scikit-learn versions and keeps unseen
    categories safe for OneHotEncoder(handle_unknown="ignore").
    """
    frame = pd.DataFrame(values).astype("string").fillna("__missing__")
    return frame.astype(str).to_numpy()


class FeaturePipeline:
    """Builds a reproducible preprocessing pipeline for numeric and categorical features."""

    def build(self, frame: pd.DataFrame, target_column: str = "is_fraud") -> ColumnTransformer:
        features = frame.drop(columns=[target_column], errors="ignore")
        numeric_features = features.select_dtypes(include="number").columns.tolist()
        categorical_features = features.select_dtypes(exclude="number").columns.tolist()

        transformers = []
        if numeric_features:
            numeric_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", numeric_pipeline, numeric_features))

        if categorical_features:
            categorical_pipeline = Pipeline(
                [
                    ("prepare", FunctionTransformer(_prepare_categorical_features, validate=False)),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            )
            transformers.append(("cat", categorical_pipeline, categorical_features))

        if not transformers:
            raise ValueError("No usable feature columns found.")

        return ColumnTransformer(transformers=transformers)


class TrainTestSplitter:
    """Wrapper around train_test_split for consistent imports in services/tests."""

    def split(self, x, y, test_size: float = 0.2, random_state: int = 42, stratify=None):
        from sklearn.model_selection import train_test_split

        return train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
