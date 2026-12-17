"""Hold-out metrics, charts and group comparison."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import metrics


def compute_metrics(y, prob, threshold: float) -> dict:
    flag = (np.asarray(prob) >= threshold).astype(int)
    return {
        "accuracy": float(metrics.accuracy_score(y, flag)),
        "precision": float(metrics.precision_score(y, flag, zero_division=0)),
        "recall": float(metrics.recall_score(y, flag, zero_division=0)),
        "f1": float(metrics.f1_score(y, flag, zero_division=0)),
        "roc_auc": float(metrics.roc_auc_score(y, prob)),
        "pr_auc": float(metrics.average_precision_score(y, prob)),
        "brier": float(metrics.brier_score_loss(y, prob)),
        "confusion_matrix": metrics.confusion_matrix(y, flag, labels=[0, 1]).tolist(),
    }


def bootstrap_interval(y, prob, scorer, seed: int, n: int = 2000) -> list[float]:
    y, prob = np.asarray(y), np.asarray(prob)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            values.append(scorer(y[idx], prob[idx]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def group_report(X, y, prob, threshold: float) -> pd.DataFrame:
    frame = X[["gender", "telecom_partner", "state"]].copy()
    frame["age_band"] = pd.cut(
        X["age"], [0, 30, 45, 60, 200], labels=["<=30", "31-45", "46-60", "61+"]
    )
    y, flag = np.asarray(y), np.asarray(prob) >= threshold
    rows = []
    for attribute in frame:
        for value in sorted(frame[attribute].dropna().unique(), key=str):
            mask = (frame[attribute] == value).to_numpy()
            pos, neg = mask & (y == 1), mask & (y == 0)
            rows.append(
                {
                    "attribute": attribute,
                    "group": str(value),
                    "customers": int(mask.sum()),
                    "churners": int(pos.sum()),
                    "churn_rate": float(y[mask].mean()),
                    "flagged_rate": float(flag[mask].mean()),
                    "recall": float(flag[pos].mean()) if pos.any() else np.nan,
                    "false_positive_rate": float(flag[neg].mean()) if neg.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _save(fig, path, synthetic):
    if synthetic:
        fig.text(
            0.5, 0.005, "SYNTHETIC DEMONSTRATION DATA", ha="center", color="firebrick", fontsize=8
        )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_plots(y, prob, threshold, cv_results, importance, out_dir, synthetic):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    metrics.RocCurveDisplay.from_predictions(y, prob, ax=ax, name="Final model")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curve (test set)")
    _save(fig, out_dir / "model_roc.png", synthetic)

    fig, ax = plt.subplots(figsize=(6, 5))
    metrics.PrecisionRecallDisplay.from_predictions(y, prob, ax=ax, name="Final model")
    ax.axhline(np.mean(y), color="k", ls="--", lw=1)
    ax.set_title("Precision-recall curve (test set)")
    _save(fig, out_dir / "model_pr.png", synthetic)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    cm = metrics.confusion_matrix(y, np.asarray(prob) >= threshold, labels=[0, 1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=["NO", "YES"],
        yticklabels=["NO", "YES"],
    )
    ax.set(
        xlabel="Predicted churn",
        ylabel="Actual churn",
        title=f"Confusion matrix (threshold {threshold:.2f})",
    )
    _save(fig, out_dir / "model_confusion_matrix.png", synthetic)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(cv_results)
    x = np.arange(len(names))
    for offset, key, label in ((-0.2, "average_precision", "PR-AUC"), (0.2, "roc_auc", "ROC-AUC")):
        ax.bar(
            x + offset,
            [cv_results[n][f"cv_{key}_mean"] for n in names],
            0.4,
            yerr=[cv_results[n][f"cv_{key}_std"] for n in names],
            capsize=3,
            label=label,
        )
    ax.set_xticks(x, names)
    ax.set(ylim=(0, 1), title="Cross-validation comparison (training data, mean and std)")
    ax.legend()
    _save(fig, out_dir / "model_comparison.png", synthetic)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = importance.iloc[::-1]
    ax.barh(top.feature, top.importance, xerr=top["std"])
    ax.set(title="Permutation importance (test set)", xlabel="Drop in PR-AUC when shuffled")
    _save(fig, out_dir / "model_feature_importance.png", synthetic)
