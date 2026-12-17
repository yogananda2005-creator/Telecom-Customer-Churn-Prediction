"""Load data and record where it came from. There is no fallback between sources."""

import hashlib
from pathlib import Path

import pandas as pd

from src.utils.config import ROOT


def load_csv(path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset has no rows: {path}")
    return df


def load_data(cfg: dict, source: str | None = None, path=None) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source) where source is synthetic, csv or mysql."""
    source = source or cfg["data"]["source"]
    if source == "mysql":
        from src.database.mysql_connection import fetch_table

        return fetch_table(), "mysql"
    if source not in ("synthetic", "csv"):
        raise ValueError(f"Unknown data source: {source}")
    key = "synthetic_path" if source == "synthetic" else "csv_path"
    file = Path(path) if path else ROOT / cfg["data"][key]
    # A file marked synthetic stays labelled synthetic whatever the config says.
    if "synthetic" in file.name.lower():
        source = "synthetic"
    return load_csv(file), source


def data_fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
