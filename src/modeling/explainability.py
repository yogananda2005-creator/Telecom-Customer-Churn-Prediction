"""Global and individual explanations. These describe the model, not causes of churn."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_table(model, X, y, columns, seed: int) -> pd.DataFrame:
    """Drop in PR-AUC when one original column is shuffled."""
    result = permutation_importance(
        model,
        X[columns],
        y,
        scoring="average_precision",
        n_repeats=30,
        random_state=seed,
        n_jobs=-1,
    )
    return pd.DataFrame(
        {
            "feature": columns,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)


def native_importance(pipeline) -> pd.DataFrame:
    """Coefficients or impurity importances of the uncalibrated fitted pipeline."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "coef_"):
        values, kind = model.coef_[0], "coefficient"
    else:
        values, kind = model.feature_importances_, "impurity_importance"
    frame = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], kind: values})
    return frame.iloc[np.argsort(-np.abs(values))].reset_index(drop=True)


def baseline_values(X: pd.DataFrame, numeric, categorical) -> dict:
    """Typical training customer: medians and most common categories."""
    base = {c: float(pd.to_numeric(X[c], errors="coerce").median()) for c in numeric}
    base.update({c: str(X[c].mode().iloc[0]) for c in categorical})
    return base


def explain_one(model, row: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    """Change in probability versus replacing each value with the typical one, one at a time."""
    actual = model.predict_proba(row)[0, 1]
    out = []
    for feature, typical in baseline.items():
        changed = row.copy()
        changed[feature] = [typical]
        effect = actual - model.predict_proba(changed)[0, 1]
        out.append(
            {
                "feature": feature,
                "value": row[feature].iloc[0],
                "typical_value": typical,
                "effect_on_probability": float(effect),
            }
        )
    frame = pd.DataFrame(out)
    order = frame.effect_on_probability.abs().sort_values(ascending=False).index
    return frame.loc[order].reset_index(drop=True)
