"""Model, calibration and threshold choices, all made on training data only."""

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import cross_val_predict

from src.modeling.train import CANDIDATES, folds


def select_model(results: dict, cfg) -> str:
    """One-standard-error rule: the simplest model close enough to the best CV PR-AUC."""
    key = "cv_average_precision"
    best = max(results, key=lambda n: results[n][f"{key}_mean"])
    margin = results[best][f"{key}_std"] / np.sqrt(cfg["training"]["cv_folds"])
    floor = results[best][f"{key}_mean"] - margin
    return next(n for n in CANDIDATES if n in results and results[n][f"{key}_mean"] >= floor)


def choose_calibration(pipeline, X, y, cfg):
    """Compare out-of-fold Brier scores. Calibrate only if it improves by at least 0.002."""
    options = {
        "none": clone(pipeline),
        "sigmoid": CalibratedClassifierCV(clone(pipeline), method="sigmoid", cv=5),
        "isotonic": CalibratedClassifierCV(clone(pipeline), method="isotonic", cv=5),
    }
    probs = {
        name: cross_val_predict(est, X, y, cv=folds(cfg), method="predict_proba")[:, 1]
        for name, est in options.items()
    }
    brier = {name: float(brier_score_loss(y, p)) for name, p in probs.items()}
    best = min(brier, key=brier.get)
    if brier["none"] - brier[best] < 0.002:
        best = "none"
    return best, options[best].fit(X, y), probs[best], brier


def threshold_table(y, prob, decision: dict) -> list[dict]:
    y = np.asarray(y)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        flag = prob >= t
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum())
        rows.append(
            {
                "threshold": float(t),
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "flagged_share": float(flag.mean()),
                "cost": fn * decision["cost_false_negative"] + fp * decision["cost_false_positive"],
            }
        )
    return rows


def choose_threshold(y, prob, decision: dict) -> float:
    if decision["threshold_override"] is not None:
        return float(decision["threshold_override"])
    return min(threshold_table(y, prob, decision), key=lambda r: r["cost"])["threshold"]
