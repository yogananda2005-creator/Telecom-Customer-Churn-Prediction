import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from common import get_model, log, setup

from src.prediction.batch_prediction import predict_batch, to_safe_csv

setup("Batch Prediction")
model, meta, cfg = get_model()
needed = ["customer_id", *meta["input_columns"]]
st.write("Upload a CSV containing these columns:")
st.code(", ".join(needed), language=None)

upload = st.file_uploader("Customer CSV", type=["csv"])
if upload is not None:
    try:
        frame = pd.read_csv(upload)
        results, rejected, warnings = predict_batch(model, meta, frame, cfg)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("The file could not be read as a UTF-8 CSV.")
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        log.error("batch failed: %s", type(exc).__name__)
        st.error(f"Prediction failed ({type(exc).__name__}).")
        st.stop()

    for warning in warnings:
        st.warning(warning)
    a, b, c = st.columns(3)
    a.metric("Scored", len(results))
    b.metric("Rejected", len(rejected))
    c.metric("Flagged YES", int(results.predicted_churn.sum()) if len(results) else 0)
    if len(rejected):
        st.subheader("Invalid records")
        st.dataframe(rejected.astype(str), hide_index=True, width="stretch")
        st.download_button(
            "Download errors (CSV)", to_safe_csv(rejected), "rejected_rows.csv", "text/csv"
        )
    if len(results):
        st.subheader("Predictions, highest risk first")
        st.dataframe(results, hide_index=True, width="stretch")
        st.download_button(
            "Download predictions (CSV)",
            to_safe_csv(results),
            "churn_predictions.csv",
            "text/csv",
            type="primary",
        )
