"""Validate the configured dataset and write reports/data_quality_report.md."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.data_loader import load_data
from src.data.data_quality import write_quality_report
from src.data.data_validation import assert_trainable, validate
from src.utils.config import ROOT, load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "csv", "mysql"])
    parser.add_argument("--path")
    args = parser.parse_args()
    cfg = load_config()
    df, source = load_data(cfg, args.source, args.path)
    result = validate(df, cfg["ranges"], cfg["data"]["expected_records"])
    write_quality_report(result, source, ROOT / "reports" / "data_quality_report.md")
    print(f"source={source} rows={result['rows']} columns={result['columns']}")
    assert_trainable(result)
    print("Validation passed.")
