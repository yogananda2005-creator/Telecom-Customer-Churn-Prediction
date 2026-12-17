"""Schema and value checks. Functions report problems and never modify the input."""

import pandas as pd

EXPECTED_COLUMNS = [
    "customer_id",
    "telecom_partner",
    "gender",
    "age",
    "state",
    "city",
    "pincode",
    "date_of_registration",
    "num_dependents",
    "estimated_salary",
    "calls_made",
    "sms_sent",
    "data_used",
    "churn",
]
INTEGER_COLUMNS = [
    "customer_id",
    "age",
    "pincode",
    "num_dependents",
    "estimated_salary",
    "calls_made",
    "sms_sent",
    "data_used",
    "churn",
]


def parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")


def validate(df: pd.DataFrame, ranges: dict, expected_records: int) -> dict:
    cols = list(df.columns)
    result = {
        "rows": len(df),
        "columns": len(cols),
        "expected_records": expected_records,
        "record_count_matches": len(df) == expected_records,
        "missing_columns": [c for c in EXPECTED_COLUMNS if c not in cols],
        "unexpected_columns": [c for c in cols if c not in EXPECTED_COLUMNS],
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(n) for c, n in df.isna().sum().items() if n},
        "duplicate_rows": int(df.duplicated().sum()),
    }
    result["duplicate_ids"] = (
        int(df["customer_id"].dropna().duplicated().sum()) if "customer_id" in df else None
    )
    result["non_numeric"] = {}
    for col in INTEGER_COLUMNS:
        if col in df:
            numbers = pd.to_numeric(df[col], errors="coerce")
            bad = int((df[col].notna() & (numbers.isna() | (numbers % 1 != 0))).sum())
            if bad:
                result["non_numeric"][col] = bad
    result["out_of_range"] = {}
    for col, (low, high) in ranges.items():
        if col in df:
            numbers = pd.to_numeric(df[col], errors="coerce")
            mask = pd.Series(False, index=df.index)
            if low is not None:
                mask |= numbers < low
            if high is not None:
                mask |= numbers > high
            if mask.any():
                result["out_of_range"][col] = int(mask.sum())
    if "churn" in df:
        target = pd.to_numeric(df["churn"], errors="coerce")
        result["invalid_target"] = int((~target.isin([0, 1])).sum())
    else:
        result["invalid_target"] = None
    if "date_of_registration" in df:
        dates = parse_dates(df["date_of_registration"])
        result["invalid_dates"] = int((df["date_of_registration"].notna() & dates.isna()).sum())
        result["date_range"] = (
            [str(dates.min().date()), str(dates.max().date())] if dates.notna().any() else None
        )
    result["categories"] = {
        c: {str(k): int(v) for k, v in df[c].value_counts().head(20).items()}
        for c in ["telecom_partner", "gender", "state", "city"]
        if c in df
    }
    return result


def assert_trainable(report: dict) -> None:
    """Stop training on problems that would make the result meaningless."""
    errors = []
    if report["missing_columns"]:
        errors.append(f"missing columns: {report['missing_columns']}")
    if report["invalid_target"]:
        errors.append(f"{report['invalid_target']} rows have a churn value other than 0/1")
    if report["duplicate_ids"]:
        errors.append(f"{report['duplicate_ids']} duplicate customer_id values")
    if errors:
        raise ValueError("Dataset cannot be used for training: " + "; ".join(errors))
