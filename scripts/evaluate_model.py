"""Evaluate the saved model once on the hold-out rows and write the evaluation report."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn import metrics as skm
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

from src.data.data_loader import data_fingerprint, load_data
from src.data.data_quality import SYNTHETIC_NOTE
from src.modeling.evaluate import bootstrap_interval, compute_metrics, group_report, make_plots
from src.modeling.explainability import native_importance, permutation_table
from src.modeling.model_selection import threshold_table
from src.modeling.train import folds, split, train_all
from src.prediction.predict import load_model
from src.utils.config import FIGURES_DIR, METRICS_PATH, ROOT


def md_table(rows: list[list], header: list[str]) -> list[str]:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows],
    ]


def main(args):
    model, meta = load_model()
    cfg = meta["config"]
    df, source = load_data(cfg, args.source, args.path)
    if data_fingerprint(df) != meta["data_sha256"]:
        raise ValueError("This dataset differs from the training dataset. Retrain first.")
    X_train, X_test, y_train, y_test = split(df, cfg)
    seed, threshold = cfg["training"]["random_seed"], meta["threshold"]
    columns = meta["input_columns"]

    prob = model.predict_proba(X_test[columns])[:, 1]
    final = compute_metrics(y_test, prob, threshold)
    at_half = compute_metrics(y_test, prob, 0.5)
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    baseline = compute_metrics(y_test, dummy.predict_proba(X_test)[:, 1], threshold)
    ci = {
        "roc_auc": bootstrap_interval(y_test, prob, skm.roc_auc_score, seed),
        "pr_auc": bootstrap_interval(y_test, prob, skm.average_precision_score, seed),
    }

    # All four tuned models, for information only: selection already happened on CV.
    results = train_all(X_train, y_train, cfg)
    others = {
        name: compute_metrics(y_test, r["estimator"].predict_proba(X_test)[:, 1], 0.5)
        for name, r in results.items()
    }

    importance = permutation_table(model, X_test, y_test, columns, seed)
    base = results[meta["selected_model"]]["estimator"]
    native = native_importance(base)
    groups = group_report(X_test, y_test, prob, threshold)

    # Does the model need gender and location? Compare CV on training data.
    reduced = clone(base)
    kept = [c for c in cfg["features"]["categorical"] if c not in ("gender", "state", "city")]
    reduced.set_params(features__categorical=kept)
    reduced.set_params(
        preprocess__transformers=[
            (n, t, kept if n == "cat" else c)
            for n, t, c in reduced.named_steps["preprocess"].transformers
        ]
    )
    without = float(
        cross_val_score(
            reduced, X_train, y_train, cv=folds(cfg), scoring="average_precision"
        ).mean()
    )
    with_all = meta["cv_results"][meta["selected_model"]]["cv_average_precision_mean"]

    synthetic = source == "synthetic"
    make_plots(y_test, prob, threshold, meta["cv_results"], importance, FIGURES_DIR, synthetic)

    summary = {
        "model_version": meta["model_version"],
        "data_source": source,
        "threshold": threshold,
        "test": final,
        "test_at_0.5": at_half,
        "baseline_no_skill": baseline,
        "confidence_95": ci,
        "test_all_models_at_0.5": others,
        "permutation_importance": importance.to_dict("records"),
        "groups": json.loads(groups.to_json(orient="records")),
        "cv_pr_auc_without_gender_location": without,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]
    cm = final["confusion_matrix"]
    table = threshold_table(y_test, prob, cfg["decision"])
    shown = [r for r in table if round(r["threshold"] * 100) in (10, 20, 30, 40, 50, 60)]
    lines = ["# Model Evaluation Report", ""]
    if synthetic:
        lines += [SYNTHETIC_NOTE]
    lines += [
        f"- Model version: `{meta['model_version']}`",
        f"- Selected model: **{meta['selected_model']}**, calibration: {meta['calibration']}",
        f"- Rows: {meta['train_rows']} train / {meta['test_rows']} test (stratified, seed {seed})",
        "",
        "## Selection protocol",
        "",
        f"1. Each model is tuned with stratified {cfg['training']['cv_folds']}-fold CV on "
        "training data, scored by PR-AUC.",
        "2. The simplest model within one standard error of the best CV PR-AUC is chosen.",
        "3. Calibration (none, sigmoid, isotonic) is chosen by out-of-fold Brier score: "
        + ", ".join(f"{k} {v:.4f}" for k, v in meta["calibration_brier_cv"].items())
        + ".",
        f"4. Threshold {threshold:.2f} minimises expected cost on out-of-fold training "
        f"predictions, assuming a missed churner costs {cfg['decision']['cost_false_negative']} "
        f"and a wasted offer costs {cfg['decision']['cost_false_positive']}. "
        "These costs are assumptions, not client figures.",
        "5. The test set is not used for any of these choices.",
        "",
        "## Cross-validation (training data)",
        "",
        *md_table(
            [
                [
                    n,
                    r["cv_average_precision_mean"],
                    r["cv_average_precision_std"],
                    r["cv_roc_auc_mean"],
                    r["cv_roc_auc_std"],
                    str(r["params"]),
                ]
                for n, r in meta["cv_results"].items()
            ],
            ["Model", "PR-AUC", "std", "ROC-AUC", "std", "Best parameters"],
        ),
        "",
        "## Final model on the test set",
        "",
        *md_table(
            [[k, final[k], at_half[k], baseline[k]] for k in keys],
            ["Metric", f"Threshold {threshold:.2f}", "Threshold 0.50", "No-skill baseline"],
        ),
        "",
        f"95% bootstrap intervals: ROC-AUC {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}, "
        f"PR-AUC {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f}.",
        "",
        f"Confusion matrix: TN {cm[0][0]}, FP {cm[0][1]}, FN {cm[1][0]}, TP {cm[1][1]}.",
        "",
        "### Classification report",
        "",
        "```",
        skm.classification_report(y_test, prob >= threshold, target_names=["NO", "YES"]),
        "```",
        "## All models on the test set (threshold 0.50, information only)",
        "",
        *md_table([[n, *[m[k] for k in keys]] for n, m in others.items()], ["Model", *keys]),
        "",
        "## Threshold trade-off on the test set (illustration, not used to choose)",
        "",
        *md_table(
            [
                [r["threshold"], r["precision"], r["recall"], r["flagged_share"], r["cost"]]
                for r in shown
            ],
            ["Threshold", "Precision", "Recall", "Share flagged", "Assumed cost"],
        ),
        "",
        "## Permutation importance (test set, drop in PR-AUC)",
        "",
        *md_table(importance.values.tolist(), list(importance.columns)),
        "",
        f"## Model-specific weights ({meta['selected_model']}, before calibration)",
        "",
        *md_table(native.head(12).values.tolist(), list(native.columns)),
        "",
        "Importance and weights show association inside this model. They do not show that a "
        "feature causes churn.",
        "",
        "## Group comparison (test set)",
        "",
        *md_table(groups.values.tolist(), list(groups.columns)),
        "",
        "Groups are small, so differences are very uncertain. This is not a fairness "
        "certification.",
        f"CV PR-AUC with all features: {with_all:.3f}; without gender, state and city: "
        f"{without:.3f}.",
        "",
        "## Figures",
        "",
        *[
            f"![{n}](figures/model_{n}.png)"
            for n in ["roc", "pr", "confusion_matrix", "comparison", "feature_importance"]
        ],
    ]
    (ROOT / "reports" / "model_evaluation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"test": final, "at_0.5": at_half, "ci": ci, "without_sensitive_cv": without}, indent=1
        )
    )
    print(importance.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "csv", "mysql"])
    parser.add_argument("--path")
    main(parser.parse_args())
