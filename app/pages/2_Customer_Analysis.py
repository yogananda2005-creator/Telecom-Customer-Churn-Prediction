import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st
from common import get_data, get_model, setup

setup("Customer Analysis")
_, _, cfg = get_model()
df, _ = get_data(cfg)
labelled = "churn" in df


def churn_chart(key, title):
    if labelled:
        g = df.groupby(key, observed=True).churn.agg(["mean", "size"]).reset_index()
        g.columns = [title, "churn_rate", "customers"]
        fig = px.bar(
            g, x=title, y="churn_rate", hover_data=["customers"], title=f"Churn rate by {title}"
        )
        fig.update_yaxes(tickformat=".0%")
    else:
        g = df.groupby(key, observed=True).size().reset_index(name="customers")
        g.columns = [title, "customers"]
        fig = px.bar(g, x=title, y="customers", title=f"Customers by {title}")
    st.plotly_chart(fig, width="stretch")


demo, partner, usage = st.tabs(["Demographics", "Telecom partner", "Usage"])
with demo:
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(df, x="age", title="Age distribution"), width="stretch")
        churn_chart("gender", "gender")
    with right:
        bands = pd.cut(df.age, [0, 30, 45, 60, 200], labels=["<=30", "31-45", "46-60", "61+"])
        churn_chart(bands.astype(str), "age band")
        churn_chart("num_dependents", "dependents")
    churn_chart("state", "state")
with partner:
    churn_chart("telecom_partner", "telecom partner")
with usage:
    feature = st.selectbox("Measure", ["data_used", "calls_made", "sms_sent", "estimated_salary"])
    values = pd.to_numeric(df[feature], errors="coerce")
    values = values.mask(values < 0)
    plot = df.assign(**{feature: values})
    if labelled:
        plot["churned"] = plot.churn.map({0: "NO", 1: "YES"})
        st.plotly_chart(
            px.box(plot, x="churned", y=feature, title=f"{feature} by churn"), width="stretch"
        )
    else:
        st.plotly_chart(px.histogram(plot, x=feature), width="stretch")
    quarters = pd.qcut(values, 4, duplicates="drop").astype(str)
    churn_chart(quarters, f"{feature} quartile")
st.caption("Differences shown are associations in this dataset, not proven causes.")
