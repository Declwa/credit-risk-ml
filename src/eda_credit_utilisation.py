
"""Analyse credit limits, utilisation and subsequent default risk."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.eda_descriptive import load_development_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"
FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

TARGET = "default_next_month"

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]

CREDIT_LIMIT_BINS = [
    0,
    50_000,
    100_000,
    200_000,
    300_000,
    500_000,
    np.inf,
]

CREDIT_LIMIT_LABELS = [
    "≤50k",
    "50k–100k",
    "100k–200k",
    "200k–300k",
    "300k–500k",
    ">500k",
]

UTILISATION_BINS = [
    -np.inf,
    0,
    0.25,
    0.50,
    0.75,
    1.00,
    np.inf,
]

UTILISATION_LABELS = [
    "≤0%",
    "0–25%",
    "25–50%",
    "50–75%",
    "75–100%",
    ">100%",
]


def calculate_utilisation(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate monthly and aggregated credit utilisation."""

    if not df["credit_limit"].gt(0).all():
        raise ValueError("Credit limits must be positive.")

    result = df.copy()

    utilisation_columns = []

    for month in MONTHS:
        column = f"utilisation_{month}"

        result[column] = (
            result[f"bill_amount_{month}"]
            / result["credit_limit"]
        )

        utilisation_columns.append(column)

    result["mean_utilisation"] = (
        result[utilisation_columns].mean(axis=1)
    )

    result["max_utilisation"] = (
        result[utilisation_columns].max(axis=1)
    )

    result["utilisation_change"] = (
        result["utilisation_sep"]
        - result["utilisation_apr"]
    )

    if not np.isfinite(
        result[utilisation_columns].to_numpy()
    ).all():
        raise ValueError("Invalid utilisation values.")

    return result


def summarise_default_risk(
    df: pd.DataFrame,
    column: str,
    bins: list,
    labels: list[str],
) -> pd.DataFrame:
    """Calculate group default rates and Wilson intervals."""

    bands = pd.cut(
        df[column],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=True,
    )

    summary = (
        df.groupby(bands, observed=True)[TARGET]
        .agg(
            customers="size",
            defaults="sum",
        )
        .reset_index()
        .rename(columns={column: "band"})
    )

    if summary["customers"].sum() != len(df):
        raise ValueError("Banding excluded customer records.")

    summary["non_defaults"] = (
        summary["customers"] - summary["defaults"]
    )

    summary["population_share_percent"] = (
        summary["customers"] / len(df) * 100
    )

    summary["default_rate_percent"] = (
        summary["defaults"]
        / summary["customers"]
        * 100
    )

    lower, upper = proportion_confint(
        count=summary["defaults"].to_numpy(),
        nobs=summary["customers"].to_numpy(),
        alpha=0.05,
        method="wilson",
    )

    summary["ci_lower_percent"] = lower * 100
    summary["ci_upper_percent"] = upper * 100

    overall_default_rate = df[TARGET].mean() * 100

    summary["relative_risk_vs_overall"] = (
        summary["default_rate_percent"]
        / overall_default_rate
    )

    return summary


def plot_default_risk(
    summary: pd.DataFrame,
    title: str,
    xlabel: str,
    filename: str,
    overall_rate: float,
) -> None:
    """Plot default rates with Wilson confidence intervals."""

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = np.arange(len(summary))

    rates = summary["default_rate_percent"].to_numpy()

    errors = np.vstack([
        rates - summary["ci_lower_percent"].to_numpy(),
        summary["ci_upper_percent"].to_numpy() - rates,
    ])

    colours = [
        "#D97757" if rate > overall_rate else "#35618D"
        for rate in rates
    ]

    ax.bar(
        positions,
        rates,
        color=colours,
        width=0.65,
        yerr=errors,
        capsize=5,
        error_kw={"elinewidth": 1.2},
    )

    ax.axhline(
        overall_rate,
        color="#555555",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall default rate: {overall_rate:.2f}%",
    )

    for position, rate, upper, count in zip(
        positions,
        rates,
        summary["ci_upper_percent"],
        summary["customers"],
    ):
        ax.annotate(
            f"{rate:.1f}%\nn={count:,}",
            xy=(position, upper),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        summary["band"].astype(str)
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=18,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Default rate (%)")

    ax.set_ylim(
        0,
        summary["ci_upper_percent"].max() * 1.30,
    )

    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.01,
        "Development dataset | "
        "Error bars: Wilson 95% confidence intervals",
        ha="center",
        fontsize=9,
        color="#666666",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def main() -> None:
    """Execute credit limit and utilisation analysis."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_development_data()
    df = calculate_utilisation(df)

    overall_rate = df[TARGET].mean() * 100

    analyses = [
        {
            "column": "credit_limit",
            "bins": CREDIT_LIMIT_BINS,
            "labels": CREDIT_LIMIT_LABELS,
            "table": "default_by_credit_limit.csv",
            "figure": "03_default_by_credit_limit.png",
            "title": "Default Risk by Credit Limit",
            "xlabel": "Credit limit band (NTD)",
        },
        {
            "column": "utilisation_sep",
            "bins": UTILISATION_BINS,
            "labels": UTILISATION_LABELS,
            "table": "default_by_recent_utilisation.csv",
            "figure": "04_default_by_recent_utilisation.png",
            "title": "Default Risk by September Utilisation",
            "xlabel": "September credit utilisation",
        },
        {
            "column": "mean_utilisation",
            "bins": UTILISATION_BINS,
            "labels": UTILISATION_LABELS,
            "table": "default_by_mean_utilisation.csv",
            "figure": "05_default_by_mean_utilisation.png",
            "title": "Default Risk by Six-Month Mean Utilisation",
            "xlabel": "Mean credit utilisation",
        },
        {
            "column": "max_utilisation",
            "bins": UTILISATION_BINS,
            "labels": UTILISATION_LABELS,
            "table": "default_by_max_utilisation.csv",
            "figure": "06_default_by_max_utilisation.png",
            "title": "Default Risk by Maximum Utilisation",
            "xlabel": "Maximum six-month credit utilisation",
        },
    ]

    print("\n=== CREDIT UTILISATION ANALYSIS ===")
    print(f"Development records: {len(df):,}")
    print(f"Overall default rate: {overall_rate:.4f}%")

    for analysis in analyses:

        summary = summarise_default_risk(
            df,
            analysis["column"],
            analysis["bins"],
            analysis["labels"],
        )

        summary.round(4).to_csv(
            TABLE_DIR / analysis["table"],
            index=False,
        )

        plot_default_risk(
            summary,
            analysis["title"],
            analysis["xlabel"],
            analysis["figure"],
            overall_rate,
        )

        print(f"\n=== {analysis['title'].upper()} ===")

        print(
            summary[
                [
                    "band",
                    "customers",
                    "defaults",
                    "default_rate_percent",
                    "ci_lower_percent",
                    "ci_upper_percent",
                    "relative_risk_vs_overall",
                ]
            ].round(2).to_string(index=False)
        )

    utilisation_columns = [
        "utilisation_sep",
        "mean_utilisation",
        "max_utilisation",
        "utilisation_change",
    ]

    outcome_summary = (
        df.groupby(TARGET)[utilisation_columns]
        .agg(["mean", "median"])
        .T
    )

    outcome_summary.columns = [
        "non_default",
        "default",
    ]

    outcome_summary.index.names = [
        "variable",
        "statistic",
    ]

    outcome_summary.round(4).to_csv(
        TABLE_DIR / "utilisation_by_outcome.csv"
    )

    print("\n=== UTILISATION BY DEFAULT OUTCOME ===")
    print(outcome_summary.round(4).to_string())

    print("\n=== EXPORT SUMMARY ===")
    print("Tables generated: 5")
    print("Figures generated: 4")
    print("Records removed: 0")
    print("Credit utilisation analysis: PASSED")


if __name__ == "__main__":
    main()
