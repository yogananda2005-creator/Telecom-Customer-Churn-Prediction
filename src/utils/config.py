"""Project paths and YAML configuration."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
METRICS_PATH = ROOT / "models" / "metrics.json"
FIGURES_DIR = ROOT / "reports" / "figures"


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config" / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    risk = cfg["risk"]
    if not 0 < risk["medium_from"] < risk["high_from"] < 1:
        raise ValueError("risk thresholds must satisfy 0 < medium_from < high_from < 1")
    override = cfg["decision"]["threshold_override"]
    if override is not None and not 0 < override < 1:
        raise ValueError("decision.threshold_override must be between 0 and 1")
    return cfg
