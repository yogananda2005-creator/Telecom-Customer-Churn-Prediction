import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from common import get_model, log, setup

from src.modeling.explainability import explain_one
from src.prediction.predict import predict_frame

setup("Individual Churn Prediction")
model, meta, cfg = get_model()
ranges, base = cfg["ranges"], meta["baseline"]
LABELS = {
    "age": "Age",
    "num_dependents": "Number of dependents",
    "estimated_salary": "Estimated salary",
    "calls_made": "Calls made",
    "sms_sent": "SMS sent",
    "data_used": "Data used (dataset units)",
    "telecom_partner": "Telecom partner",
    "gender": "Gender",
    "state": "State",
    "city": "City",
}

with st.form("customer"):
    left, right = st.columns(2)
    values = {}
    for name in meta["numeric_features"]:
        low, high = ranges.get(name, [0, None])
        values[name] = left.number_input(
            LABELS.get(name, name), min_value=low, max_value=high, value=int(base[name]), step=1
        )
    for name in meta["categorical_features"]:
        options = meta["categories"][name]
        values[name] = right.selectbox(
            LABELS.get(name, name), options, index=options.index(base[name])
        )
    if "date_of_registration" in meta["input_columns"]:
        values["date_of_registration"] = str(right.date_input("Date of registration"))
    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    if any(v is None for v in values.values()):
        st.error("Please fill in every field.")
        st.stop()
    row = pd.DataFrame([values])[meta["input_columns"]]
    result = predict_frame(model, meta, row, cfg).iloc[0]
    log.info("single prediction model=%s category=%s", meta["model_version"], result.risk_category)
    a, b, c, d = st.columns(4)
    a.metric("Churn probability", f"{result.churn_probability:.1%}")
    b.metric("Risk score (0-100)", int(result.churn_risk_score))
    c.metric("Churn flag", result.churn_flag)
    d.metric("Risk category", result.risk_category)
    threshold = cfg["decision"]["threshold_override"] or meta["threshold"]
    st.caption(
        f"Flag is YES at {threshold:.0%} or more. Risk categories use separate bands, "
        "so a customer can be flagged YES while still in the Low band."
    )

    st.subheader("What moved this estimate")
    explanation = explain_one(model, row, {k: base[k] for k in base if k in row.columns})
    explanation["effect (points)"] = (explanation.pop("effect_on_probability") * 100).round(1)
    st.dataframe(explanation.head(5).astype(str), hide_index=True, width="stretch")
    st.caption(
        "Each row shows how the probability differs from using a typical value for that "
        "field alone. It explains the model, not why a customer would leave. An estimate "
        "is never a guarantee."
    )
