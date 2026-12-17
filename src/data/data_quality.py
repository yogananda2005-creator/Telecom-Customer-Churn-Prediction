"""Render the validation result as a Markdown data quality report."""

from pathlib import Path

SYNTHETIC_NOTE = (
    "> **SYNTHETIC DEMONSTRATION DATA.** These results describe generated records, "
    "not the client's customers.\n"
)


def write_quality_report(result: dict, source: str, path: Path) -> None:
    def counts(d):
        return ", ".join(f"{k}: {v}" for k, v in d.items()) if d else "none"

    lines = ["# Data Quality Report", ""]
    if source == "synthetic":
        lines.append(SYNTHETIC_NOTE)
    lines += [
        f"- Data source: `{source}`",
        f"- Records: {result['rows']} (specification: {result['expected_records']}, "
        f"match: {'yes' if result['record_count_matches'] else 'NO'})",
        f"- Columns: {result['columns']} (specification: 14)",
        f"- Missing columns: {result['missing_columns'] or 'none'}",
        f"- Unexpected columns: {result['unexpected_columns'] or 'none'}",
        f"- Missing values: {counts(result['missing_values'])}",
        f"- Duplicate rows: {result['duplicate_rows']}",
        f"- Duplicate customer_id values: {result['duplicate_ids']}",
        f"- Non-integer values in numeric columns: {counts(result['non_numeric'])}",
        f"- Out-of-range values: {counts(result['out_of_range'])}",
        f"- Invalid target values: {result['invalid_target']}",
        f"- Unparseable registration dates: {result.get('invalid_dates')}",
        f"- Registration date range: {result.get('date_range')}",
        "",
        "## Data types",
        "",
        "| Column | Type |",
        "|---|---|",
    ]
    lines += [f"| {c} | {t} |" for c, t in result["dtypes"].items()]
    lines += ["", "## Categorical values (top 20)", ""]
    lines += [f"- **{c}**: {counts(v)}" for c, v in result["categories"].items()]
    lines += [
        "",
        "## Treatment",
        "",
        "The source file is never modified. In the model pipeline, negative usage values are "
        "treated as missing and median-imputed using training rows only. "
        "At prediction time, out-of-range rows are rejected with an error message.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
