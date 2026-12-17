
"""Shared loading, warnings and error handling for the Streamlit pages."""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_loader import load_data  # noqa: E402
from src.prediction.batch_prediction import predict_batch  # noqa: E402
from src.prediction.predict import load_model  # noqa: E402
from src.utils.config import METADATA_PATH, METRICS_PATH, load_config  # noqa: E402
from src.utils.logging_config import get_logger  # noqa: E402

log = get_logger("app")


def setup(title: str):
    st.set_page_config(page_title=f"{title} | Telecom Churn", layout="wide")
    st.title(title)


def synthetic_warning(source: str):
    if source == "synthetic":
        st.caption(
            "Demo version · Model trained using synthetic sample data."
        )


@st.cache_resource
def _cached_model(metadata_mtime: float):
    return load_model()


def get_model():
    """Return (model, metadata, config) or stop the page with a readable message."""
    try:
        mtime = METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else 0
        model, meta = _cached_model(mtime)
        cfg = load_config()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    synthetic_warning(meta["data_source"])
    return model, meta, cfg


def get_data(cfg):
    try:
        df, source = load_data(cfg)
    except Exception as exc:  # show a safe message, keep details in the log
        log.error("data load failed: %s", type(exc).__name__)
        st.error(
            f"Could not load the configured dataset ({type(exc).__name__}). "
            "Check config/config.yaml."
        )
        st.stop()
    st.caption(f"Dataset source: {source} · {len(df):,} records")
    return df, source


def get_scored(model, meta, cfg):
    df, source = get_data(cfg)
    try:
        results, rejected, _ = predict_batch(model, meta, df, cfg)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if len(rejected):
        st.info(f"{len(rejected)} record(s) failed validation and are not scored.")
    return df, results


def get_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
