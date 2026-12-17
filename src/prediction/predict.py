"""Load a verified model artifact and predict."""

import hashlib
import json

import joblib
import pandas as pd

from src.prediction.risk_scoring import score
from src.utils.config import METADATA_PATH, MODEL_PATH


def load_model(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    """Joblib files can execute code: load only artifacts produced by this project."""
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Model not found. Run: python scripts/train_model.py")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != metadata["artifact_sha256"]:
        raise ValueError("Model file does not match its metadata checksum. Retrain the model.")
    return joblib.load(model_path), metadata


def predict_frame(model, metadata: dict, frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    columns = metadata["input_columns"]
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    threshold = cfg["decision"]["threshold_override"] or metadata["threshold"]
    result = score(model.predict_proba(frame[columns])[:, 1], threshold, cfg["risk"])
    result.index = frame.index
    return result
