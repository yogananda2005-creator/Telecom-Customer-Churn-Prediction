"""Shared fixtures. Tests train into a temporary folder and never touch models/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import pytest
from make_synthetic_data import generate
from train_model import run

from src.utils.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def df():
    return generate(300, seed=7)


@pytest.fixture(scope="session")
def trained(cfg, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    paths = folder / "model.joblib", folder / "metadata.json"
    model, meta, results = run(
        cfg,
        generate(400, seed=7),
        "synthetic",
        *paths,
        names=["Logistic Regression", "Decision Tree"],
    )
    return {"model": model, "meta": meta, "results": results, "paths": paths}
