import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px
import streamlit as st
from common import get_model, get_scored, setup

setup("Executive Dashboard")
model, meta, cfg = get_model()
df, results = get_scored(model, meta, cfg)

cols = st.columns(5)
cols[0].metric("Total customers", f"{len(df):,}")
actual = f"{df['churn'].mean():.1%}" if "churn" in df else "n/a"
cols[1].metric("Actual churn rate", actual)
cols[2].metric("Predicted to churn", f"{int(results.predicted_churn.sum()):,}")
cols[3].metric("High risk", f"{int((results.risk_category == 'High').sum()):,}")
cols[4].metric("Avg churn probability", f"{results.churn_probability.mean():.1%}")
st.caption(
    "These records include the rows used for training, so figures here are not a "
    "measure of model accuracy. See Model Performance."
)

left, right = st.columns(2)
order = ["Low", "Medium", "High"]
counts = results.risk_category.value_counts().reindex(order, fill_value=0).reset_index()
counts.columns = ["risk_category", "customers"]
left.plotly_chart(
    px.bar(
        counts,
        x="risk_category",
        y="customers",
        color="risk_category",
        title="Customers by risk category",
        color_discrete_map={"Low": "#55a868", "Medium": "#dd8452", "High": "#c44e52"},
    ),
    width="stretch",
)
right.plotly_chart(
    px.histogram(
        results, x="churn_probability", nbins=30, title="Distribution of predicted probability"
    ),
    width="stretch",
)
left.plotly_chart(
    px.pie(df, names="telecom_partner", title="Customers by telecom partner"), width="stretch"
)
right.plotly_chart(px.histogram(df, x="state", title="Customers by state"), width="stretch")

st.subheader("Retention priority list (top 50)")
st.caption("Ranked by predicted probability only. Customer value and offer cost are not included.")
st.dataframe(results.head(50), hide_index=True, width="stretch")
