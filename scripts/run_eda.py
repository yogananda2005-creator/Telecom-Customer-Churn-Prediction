"""Exploratory analysis: statistics, figures and insights computed from the data."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.data.data_loader import load_data
from src.data.data_quality import SYNTHETIC_NOTE
from src.data.data_validation import parse_dates
from src.utils.config import FIGURES_DIR, ROOT, load_config

NUMERIC = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]
CATEGORICAL = ["telecom_partner", "gender", "state", "city"]


def numeric_summary(df):
    rows = {}
    for col in NUMERIC:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        rows[col] = {
            "mean": s.mean(),
            "median": s.median(),
            "mode": s.mode().iloc[0],
            "std": s.std(),
            "min": s.min(),
            "q1": q1,
            "q3": q3,
            "max": s.max(),
            "skew": s.skew(),
            "iqr_outliers": int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum()),
        }
    return pd.DataFrame(rows).T.round(2)


def association_tests(df):
    """Mann-Whitney / chi-square p-values with Holm correction for multiple tests."""
    rows = []
    for col in NUMERIC:
        a, b = df.loc[df.churn == 1, col].dropna(), df.loc[df.churn == 0, col].dropna()
        u, p = stats.mannwhitneyu(a, b)
        rows.append(
            {
                "feature": col,
                "test": "Mann-Whitney U",
                "effect": 2 * u / (len(a) * len(b)) - 1,
                "p_value": p,
            }
        )
    for col in CATEGORICAL:
        table = pd.crosstab(df[col], df.churn)
        chi2, p, _, _ = stats.chi2_contingency(table)
        v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
        rows.append({"feature": col, "test": "Chi-square", "effect": v, "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value", ignore_index=True)
    m = len(out)
    adjusted = np.maximum.accumulate(out.p_value.to_numpy() * (m - np.arange(m)))
    out["p_holm"] = np.minimum(adjusted, 1)
    return out


def rate_by(df, key):
    g = df.groupby(key, observed=True).churn.agg(["size", "mean"])
    g.columns = ["customers", "churn_rate"]
    return g


def figures(df, out, synthetic):
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    def save(fig, name):
        if synthetic:
            fig.text(
                0.5,
                0.004,
                "SYNTHETIC DEMONSTRATION DATA",
                ha="center",
                color="firebrick",
                fontsize=9,
            )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"eda_{name}.png", dpi=160)
        plt.close(fig)

    labelled = df.assign(churned=df.churn.map({0: "NO", 1: "YES"}))

    fig, ax = plt.subplots(figsize=(5, 4))
    counts = labelled.churned.value_counts().reindex(["NO", "YES"])
    bars = ax.bar(counts.index, counts.values, color=["#4c72b0", "#c44e52"])
    ax.bar_label(bars, labels=[f"{v} ({v / len(df):.1%})" for v in counts.values])
    ax.set(title="Churn distribution", xlabel="Churned", ylabel="Customers")
    save(fig, "churn_distribution")

    for name, kind in (("histograms", "hist"), ("boxplots", "box")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, col in zip(axes.flat, NUMERIC, strict=True):
            if kind == "hist":
                sns.histplot(df[col], ax=ax, bins=25)
            else:
                sns.boxplot(data=labelled, x="churned", y=col, order=["NO", "YES"], ax=ax)
            ax.set_title(col)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        df[[*NUMERIC, "churn"]].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Correlation heatmap")
    save(fig, "correlation_heatmap")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=labelled, x="age", hue="churned", multiple="stack", bins=20, ax=ax)
    ax.set_title("Customer age distribution")
    save(fig, "age_distribution")

    for col in CATEGORICAL:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        g = rate_by(df, col).sort_values("customers", ascending=False)
        axes[0].barh(g.index.astype(str), g.customers)
        axes[0].set_title(f"Customers by {col}")
        axes[1].barh(g.index.astype(str), g.churn_rate * 100, color="#c44e52")
        axes[1].axvline(df.churn.mean() * 100, color="k", ls="--", lw=1)
        axes[1].set_title(f"Churn % by {col} (dashed: overall)")
        save(fig, f"churn_by_{col}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, NUMERIC, strict=True):
        key = df[col] if col == "num_dependents" else pd.qcut(df[col], 4, duplicates="drop")
        g = rate_by(df, key)
        labels = [f"Q{i + 1}" for i in range(len(g))] if col != "num_dependents" else g.index
        ax.bar([str(v) for v in labels], g.churn_rate * 100, color="#c44e52")
        ax.set(title=f"Churn % by {col}", ylim=(0, max(50, g.churn_rate.max() * 120)))
    save(fig, "churn_percentage_by_feature")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=labelled, x="calls_made", y="data_used", hue="churned", s=22, ax=ax)
    ax.set_title("Usage behaviour: calls and data")
    save(fig, "usage_behaviour")

    segments = segment_table(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.heatmap(
        segments * 100, annot=True, fmt=".1f", cmap="Reds", ax=ax, cbar_kws={"label": "churn %"}
    )
    ax.set_title("Customer segments: churn % by age band and data usage")
    save(fig, "customer_segments")


def segment_table(df):
    age = pd.cut(df.age, [0, 30, 45, 60, 200], labels=["<=30", "31-45", "46-60", "61+"])
    usage = pd.qcut(df.data_used, 3, labels=["Low data", "Mid data", "High data"])
    return (
        df.groupby([age.rename("age_band"), usage.rename("usage")], observed=False)
        .churn.mean()
        .unstack()
    )


def insights(df, tests):
    lines = [f"Overall churn rate is {df.churn.mean():.1%} ({int(df.churn.sum())} of {len(df)})."]
    significant = tests[tests.p_holm < 0.05]
    for row in significant.itertuples():
        if row.test == "Mann-Whitney U":
            med = df.groupby("churn")[row.feature].median()
            word = "lower" if row.effect < 0 else "higher"
            lines.append(
                f"Churners tend to have {word} {row.feature} (median {med[1]:g} vs {med[0]:g}; "
                f"rank-biserial {row.effect:.2f}, Holm p {row.p_holm:.2g})."
            )
        else:
            g = rate_by(df, row.feature).churn_rate
            lines.append(
                f"Churn differs by {row.feature}: {g.idxmax()} {g.max():.1%} vs "
                f"{g.idxmin()} {g.min():.1%} (Holm p {row.p_holm:.2g})."
            )
    weak = tests[tests.p_holm >= 0.05].feature.tolist()
    if weak:
        lines.append(
            "No clear association after multiple-test correction: "
            + ", ".join(weak)
            + ". This does not prove there is none."
        )
    return lines


def main(args):
    cfg = load_config()
    df, source = load_data(cfg, args.source, args.path)
    synthetic = source == "synthetic"
    for col in NUMERIC:
        values = pd.to_numeric(df[col], errors="coerce")
        df[col] = values.mask(values < 0)  # negative values are treated as missing
    figures(df, FIGURES_DIR, synthetic)
    tests = association_tests(df)
    summary = numeric_summary(df)
    notes = insights(df, tests)

    lines = ["# Exploratory Data Analysis Summary", ""]
    if synthetic:
        lines.append(SYNTHETIC_NOTE)
    lines += [
        "## Insights",
        "",
        *[f"- {n}" for n in notes],
        "",
        "These are associations, not causes.",
        "",
        "## Numerical features",
        "",
        "```",
        summary.to_string(),
        "```",
        "",
        "## Categorical distributions and churn rates",
        "",
    ]
    for col in CATEGORICAL:
        lines += [f"### {col}", "", "```", rate_by(df, col).round(3).to_string(), "```", ""]
    lines += ["## Association tests", "", "```", tests.round(4).to_string(index=False), "```", ""]
    dates = parse_dates(df.date_of_registration)
    reference = cfg["features"]["tenure_reference_date"]
    if reference:
        tenure = (pd.Timestamp(reference) - dates).dt.days
        lines += [
            "## Churn by tenure",
            "",
            "```",
            rate_by(df, pd.qcut(tenure, 4)).round(3).to_string(),
            "```",
        ]
    else:
        lines += [
            "## Tenure",
            "",
            "Not analysed: the specification gives no valid reference date. "
            f"Registration dates run from {dates.min().date()} to {dates.max().date()}.",
        ]
    lines += ["", "## Figures", ""]
    lines += [f"![{p.stem}](figures/{p.name})" for p in sorted(FIGURES_DIR.glob("eda_*.png"))]
    (ROOT / "reports" / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(notes))
    print(f"{len(list(FIGURES_DIR.glob('eda_*.png')))} figures written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "csv", "mysql"])
    parser.add_argument("--path")
    main(parser.parse_args())
