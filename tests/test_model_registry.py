from app.ml.registry import ModelRegistry
from app.ml.training import ModelTrainer


def test_model_registry_saves_and_loads_pipeline(valid_frame, tmp_path):
    model, _ = ModelTrainer().train(valid_frame, "is_fraud", "dummy", 0.3, 42)
    registry = ModelRegistry(tmp_path)
    model_id = registry.save(model, metadata={"algorithm": "dummy"})
    loaded = registry.load(model_id)
    assert loaded is not None
    preds = loaded.predict(valid_frame.drop(columns=["is_fraud"]))
    assert len(preds) == len(valid_frame)
