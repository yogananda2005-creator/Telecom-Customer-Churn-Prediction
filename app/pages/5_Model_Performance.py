import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from common import get_metrics, get_model, setup

from src.utils.config import FIGURES_DIR

setup("Model Performance")
_, meta, _ = get_model()
report = get_metrics()
if not report or report["model_version"] != meta["model_version"]:
    st.error(
        "Evaluation is missing or belongs to another model. Run: python scripts/evaluate_model.py"
    )
    st.stop()

test = report["test"]
cols = st.columns(6)
for col, (label, key) in zip(
    cols,
    [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
    ],
    strict=True,
):
    col.metric(label, f"{test[key]:.3f}")
st.caption(f"Hold-out test set of {meta['test_rows']} rows, threshold {meta['threshold']:.2f}.")

left, right = st.columns(2)
figures = [
    "model_confusion_matrix",
    "model_roc",
    "model_pr",
    "model_comparison",
    "model_feature_importance",
]
for i, name in enumerate(figures):
    path = FIGURES_DIR / f"{name}.png"
    if path.exists():
        (left if i % 2 == 0 else right).image(str(path), width="stretch")
st.subheader("All models on the test set (threshold 0.50, information only)")
table = pd.DataFrame(report["test_all_models_at_0.5"]).T.drop(columns="confusion_matrix")
st.dataframe(table.astype(float).round(3), width="stretch")
st.subheader("Group comparison")
st.dataframe(pd.DataFrame(report["groups"]).round(3), hide_index=True, width="stretch")
st.caption("Small groups; not a fairness certification.")
