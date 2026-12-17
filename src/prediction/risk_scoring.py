"""Probability -> 0-100 score, churn flag and risk category."""

import numpy as np
import pandas as pd


def score(probabilities, threshold: float, risk: dict) -> pd.DataFrame:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Probabilities must be a 1-D array of values between 0 and 1")
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    flag = (p >= threshold).astype(int)
    category = np.where(
        p >= risk["high_from"], "High", np.where(p >= risk["medium_from"], "Medium", "Low")
    )
    return pd.DataFrame(
        {
            "churn_probability": np.round(p, 4),
            "churn_risk_score": np.floor(p * 100 + 0.5).astype(int),
            "predicted_churn": flag,
            "churn_flag": np.where(flag == 1, "YES", "NO"),
            "risk_category": category,
        }
    )
