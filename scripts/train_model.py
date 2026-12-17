"""Train and compare four models, choose one, and save the versioned artifact."""

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import sklearn

from src.data.data_loader import data_fingerprint, load_data
from src.data.data_validation import assert_trainable, validate
from src.modeling.explainability import baseline_values
from src.modeling.model_selection import choose_calibration, choose_threshold, select_model
from src.modeling.train import split, train_all
from src.utils.config import METADATA_PATH, MODEL_PATH, load_config
from src.utils.logging_config import get_logger

log = get_logger("train")


def run(cfg, df, source, model_path=MODEL_PATH, metadata_path=METADATA_PATH, names=None):
    assert_trainable(validate(df, cfg["ranges"], cfg["data"]["expected_records"]))
    X_train, X_test, y_train, y_test = split(df, cfg)
    results = train_all(X_train, y_train, cfg, names)
    selected = select_model(results, cfg)
    base = results[selected]["estimator"]
    method, model, oof, brier = choose_calibration(base, X_train, y_train, cfg)
    threshold = choose_threshold(y_train, oof, cfg["decision"])

    builder = base.named_steps["features"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    now = datetime.now(UTC)
    metadata = {
        "model_version": f"{now:%Y%m%d%H%M%S}-{digest[:8]}",
        "trained_at_utc": now.isoformat(timespec="seconds"),
        "data_source": source,
        "data_sha256": data_fingerprint(df),
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_churn_rate": float(y_train.mean()),
        "selected_model": selected,
        "calibration": method,
        "calibration_brier_cv": brier,
        "threshold": threshold,
        "input_columns": builder.input_columns,
        "numeric_features": list(builder.numeric),
        "categorical_features": list(builder.categorical),
        "categories": {
            c: sorted(X_train[c].dropna().astype(str).unique()) for c in builder.categorical
        },
        "baseline": baseline_values(X_train, builder.numeric, builder.categorical),
        "cv_results": {
            n: {k: v for k, v in r.items() if k != "estimator"} for n, r in results.items()
        },
        "config": cfg,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "artifact_sha256": digest,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    log.info(
        "trained %s (calibration=%s, threshold=%.2f, data=%s)", selected, method, threshold, source
    )
    return model, metadata, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "csv", "mysql"])
    parser.add_argument("--path")
    args = parser.parse_args()
    cfg = load_config()
    df, source = load_data(cfg, args.source, args.path)
    _, meta, results = run(cfg, df, source)
    for name, r in results.items():
        print(
            f"{name:20s} CV PR-AUC {r['cv_average_precision_mean']:.3f} "
            f"+/- {r['cv_average_precision_std']:.3f}  ROC-AUC {r['cv_roc_auc_mean']:.3f}"
        )
    print(
        f"selected={meta['selected_model']} calibration={meta['calibration']} "
        f"threshold={meta['threshold']} brier={meta['calibration_brier_cv']}"
    )
