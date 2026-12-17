"""Score a customer CSV and write predictions ranked for retention campaigns."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.data_loader import load_csv
from src.prediction.batch_prediction import predict_batch, to_safe_csv
from src.prediction.predict import load_model
from src.utils.config import ROOT, load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cfg = load_config()
    parser.add_argument("--input", default=ROOT / cfg["data"]["synthetic_path"])
    parser.add_argument("--output", default=ROOT / "data" / "processed" / "predictions.csv")
    args = parser.parse_args()
    model, meta = load_model()
    results, rejected, warnings = predict_batch(model, meta, load_csv(args.input), cfg)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(to_safe_csv(results), encoding="utf-8")
    if len(rejected):
        output.with_name(output.stem + "_rejected.csv").write_text(
            to_safe_csv(rejected), encoding="utf-8"
        )
    for warning in warnings:
        print("warning:", warning)
    print(f"model data source: {meta['data_source']}")
    print(
        f"scored={len(results)} rejected={len(rejected)} "
        f"flagged={int(results.predicted_churn.sum())}"
    )
    print(results.risk_category.value_counts().to_string())
    print(f"written: {output}")
