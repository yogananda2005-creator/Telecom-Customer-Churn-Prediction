import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from common import get_model, setup

setup("About Project")
_, meta, cfg = get_model()
st.markdown(f"""
**Project reference:** {cfg["project"]["reference"]} · **Client category:** Telecom service provider

**Goals:** identify patterns associated with churn, estimate churn probability, score risk,
flag customers (YES/NO) and prioritise retention campaigns.

**Model:** {meta["selected_model"]}, version `{meta["model_version"]}`, trained on
`{meta["data_source"]}` data.

**Risk bands (demonstration defaults, not approved policy):** Low below
{cfg["risk"]["medium_from"]:.0%}, Medium up to {cfg["risk"]["high_from"]:.0%}, High from
{cfg["risk"]["high_from"]:.0%}.

**Limits:** predictions are estimates that support, not replace, business decisions.
Associations are not causes. No fairness certification is claimed.
""")
