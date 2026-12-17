"""Home page. Run from the project root: streamlit run app/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from common import get_model, setup

setup("Telecom Customer Churn Prediction")
_, meta, cfg = get_model()

st.write(
    "Find customers who may leave, score their risk, and rank them for retention campaigns. "
    "Use the sidebar to open a page."
)
a, b, c = st.columns(3)
a.metric("Model", meta["selected_model"])
b.metric("Decision threshold", f"{cfg['decision']['threshold_override'] or meta['threshold']:.0%}")
c.metric("Trained on", f"{meta['train_rows']} rows")
st.info("Predictions support business decisions; they do not replace them.")
