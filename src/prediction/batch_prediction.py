"""Row-level validation and scoring for uploaded or stored customer files."""

import pandas as pd

from src.data.data_validation import parse_dates
from src.prediction.predict import predict_frame
from src.utils.logging_config import get_logger

log = get_logger("batch")


def validate_rows(frame: pd.DataFrame, metadata: dict, ranges: dict):
    """Return (errors per row, warnings). File-level problems raise ValueError."""
    needed = ["customer_id", *metadata["input_columns"]]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The file has no data rows")

    errors = pd.Series("", index=frame.index, dtype=object)
    warnings = []

    def add(mask, message):
        errors[mask] = errors[mask] + message + "; "

    add(frame["customer_id"].isna(), "customer_id is missing")
    add(
        frame["customer_id"].notna() & frame["customer_id"].duplicated(keep=False),
        "customer_id is duplicated",
    )
    for col in metadata["numeric_features"]:
        numbers = pd.to_numeric(frame[col], errors="coerce")
        add(frame[col].notna() & numbers.isna(), f"{col} is not a number")
        low, high = ranges.get(col, [None, None])
        if low is not None:
            add(numbers < low, f"{col} is below {low}")
        if high is not None:
            add(numbers > high, f"{col} is above {high}")
        add(numbers.isin([float("inf"), float("-inf")]), f"{col} is infinite")
    if "date_of_registration" in metadata["input_columns"]:
        dates = parse_dates(frame["date_of_registration"])
        add(frame["date_of_registration"].notna() & dates.isna(), "invalid registration date")

    features = frame[metadata["input_columns"]]
    add(features.isna().all(axis=1), "all feature values are missing")
    blank = int((features.isna().any(axis=1) & ~features.isna().all(axis=1)).sum())
    if blank:
        warnings.append(f"{blank} row(s) have blank values, filled from training data.")
    for col, known in metadata["categories"].items():
        unseen = sorted(set(frame[col].dropna().astype(str)) - set(known))
        if unseen:
            warnings.append(f"Unseen {col} value(s), treated as unknown: {', '.join(unseen[:5])}")
    ignored = [c for c in frame.columns if c not in needed and c != "churn"]
    if ignored:
        warnings.append(f"Columns not used by the model: {', '.join(map(str, ignored))}")
    return errors.str.rstrip("; "), warnings


def predict_batch(model, metadata: dict, frame: pd.DataFrame, cfg: dict):
    """Return (predictions ranked by risk, rejected rows, warnings)."""
    frame = frame.reset_index(drop=True)
    errors, warnings = validate_rows(frame, metadata, cfg["ranges"])
    valid = frame[errors == ""]
    rejected = pd.DataFrame(
        {
            "row_number": errors[errors != ""].index + 2,  # spreadsheet row, header is row 1
            "customer_id": frame.loc[errors != "", "customer_id"],
            "error": errors[errors != ""],
        }
    ).reset_index(drop=True)
    columns = [
        "customer_id",
        "churn_probability",
        "churn_risk_score",
        "predicted_churn",
        "churn_flag",
        "risk_category",
        "retention_priority",
    ]
    if valid.empty:
        results = pd.DataFrame(columns=columns)
    else:
        results = predict_frame(model, metadata, valid, cfg)
        results.insert(0, "customer_id", valid["customer_id"])
        results = results.sort_values("churn_probability", ascending=False, kind="stable")
        results["retention_priority"] = range(1, len(results) + 1)
        results = results.reset_index(drop=True)
    log.info(
        "batch prediction model=%s valid=%d rejected=%d",
        metadata["model_version"],
        len(results),
        len(rejected),
    )
    return results, rejected, warnings


def to_safe_csv(frame: pd.DataFrame) -> str:
    """CSV text with spreadsheet formula injection neutralised."""
    safe = frame.copy()
    for col in safe.select_dtypes(exclude="number"):
        safe[col] = safe[col].map(
            lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v
        )
    return safe.to_csv(index=False)
