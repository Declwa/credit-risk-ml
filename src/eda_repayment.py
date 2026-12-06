
"""Analyse historical repayment behaviour and subsequent default."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.eda_descriptive import load_development_data
from src.eda_credit_utilisation import calculate_utilisation


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"
FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

TARGET = "default_next_month"

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]

REPAYMENT_COLUMNS = [
    f"repayment_status_{month}"
    for month in MONTHS
]


def calculate_repayment_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate customer-level repayment characteristics."""

    result = df.copy()

    repayment = result[REPAYMENT_COLUMNS]

    delinquent = repayment.gt(0)

    result["delinquent_months"] = delinquent.sum(axis=1)

    result["max_repayment_delay"] = (
        repayment.clip(lower=0).max(axis=1)
    )

    result["mean_repayment_delay"] = (
        repayment.clip(lower=0).mean(axis=1)
    )

    result["recent_delinquency"] = (
        result["repayment_status_sep"].gt(0).astype(int)
    )

    result["recent_consecutive_delinquency"] = (
        delinquent.astype(int)
        .cumprod(axis=1)
        .sum(axis=1)
    )

    result["months_with_status_minus2"] = (
        repayment.eq(-2).sum(axis=1)
    )

    result["months_with_status_zero"] = (
        repayment.eq(0).sum(axis=1)
    )

    return result


def summarise_risk(
    df: pd.DataFrame,
    column: str,
) -> pd.DataFrame:
    """Calculate default rates and descriptive Wilson intervals."""

    summary = (
        df.groupby(column, observed=True)[TARGET]
        .agg(
            customers="size",
            defaults="sum",
        )
        .reset_index()
    )

    if summary["customers"].sum() != len(df):
        raise ValueError("Risk summary excluded records.")

    summary["default_rate_percent"] = (
        summary["defaults"]
        / summary["customers"]
        * 100
    )

    lower, upper = proportion_confint(
        summary["defaults"].to_numpy(),
        summary["customers"].to_numpy(),
        alpha=0.05,
        method="wilson",
    )

    summary["ci_lower_percent"] = lower * 100
    summary["ci_upper_percent"] = upper * 100

    summary["relative_risk_vs_overall"] = (
        summary["default_rate_percent"]
        / (df[TARGET].mean() * 100)
    )

    return summary


def plot_risk(
    summary: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    filename: str,
    overall_rate: float,
) -> None:
    """Visualise repayment-related default risk."""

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
        capsize=4,
        error_kw={"elinewidth": 1.2},
    )

    ax.axhline(
        overall_rate,
        linestyle="--",
        color="#555555",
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
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(summary[column].astype(str))

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=18,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Default rate (%)")
    ax.set_ylim(0, 120)

    ax.legend(loc="upper left")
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


def analyse_monthly_delinquency(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare default rates by historical month and delinquency."""

    records = []

    for month in reversed(MONTHS):

        delayed = df[f"repayment_status_{month}"].gt(0)

        for status, label in [
            (False, "No positive delay code"),
            (True, "Delinquent"),
        ]:
            group = df.loc[delayed.eq(status)]

            count = len(group)
            defaults = int(group[TARGET].sum())

            lower, upper = proportion_confint(
                defaults,
                count,
                alpha=0.05,
                method="wilson",
            )

            records.append({
                "month": month,
                "repayment_group": label,
                "customers": count,
                "defaults": defaults,
                "default_rate_percent": (
                    defaults / count * 100
                ),
                "ci_lower_percent": lower * 100,
                "ci_upper_percent": upper * 100,
            })

    return pd.DataFrame(records)


def plot_monthly_delinquency(
    summary: pd.DataFrame,
) -> None:
    """Visualise the association by month of repayment history."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for label, colour in [
        ("No positive delay code", "#35618D"),
        ("Delinquent", "#D97757"),
    ]:
        group = summary.loc[
            summary["repayment_group"].eq(label)
        ]

        rates = group["default_rate_percent"].to_numpy()

        errors = np.maximum(
            0,
            np.vstack([
                rates - group["ci_lower_percent"].to_numpy(),
                group["ci_upper_percent"].to_numpy() - rates,
            ]),
        )

        ax.errorbar(
            group["month"].str.title(),
            rates,
            yerr=errors,
            marker="o",
            linewidth=2,
            capsize=4,
            color=colour,
            label=label,
        )

    ax.set_title(
        "Historical Delinquency and Subsequent Default Risk",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Repayment history month (2005)")
    ax.set_ylabel("Subsequent default rate (%)")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "11_monthly_delinquency_risk.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def analyse_utilisation_interaction(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Explore non-positive utilisation and delinquency jointly."""

    result = calculate_utilisation(df)

    result["utilisation_group"] = np.where(
        result["mean_utilisation"].le(0),
        "Non-positive mean utilisation",
        "Positive mean utilisation",
    )

    result["delinquency_group"] = np.where(
        result["delinquent_months"].gt(0),
        "Historical delinquency",
        "No positive delay code",
    )

    summary = (
        result.groupby(
            ["utilisation_group", "delinquency_group"]
        )[TARGET]
        .agg(
            customers="size",
            defaults="sum",
        )
        .reset_index()
    )

    summary["default_rate_percent"] = (
        summary["defaults"]
        / summary["customers"]
        * 100
    )

    return summary


def main() -> None:
    """Execute repayment behaviour analysis."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_development_data()
    df = calculate_repayment_features(df)

    overall_rate = df[TARGET].mean() * 100

    analyses = [
        (
            "repayment_status_sep",
            "Default Risk by September Repayment Status",
            "September repayment status code",
            "default_by_repayment_status.csv",
            "07_default_by_repayment_status.png",
        ),
        (
            "delinquent_months",
            "Default Risk by Number of Delinquent Months",
            "Months with positive repayment delay",
            "default_by_delinquent_months.csv",
            "08_default_by_delinquent_months.png",
        ),
        (
            "max_repayment_delay",
            "Default Risk by Maximum Repayment Delay",
            "Maximum repayment delay (months)",
            "default_by_max_repayment_delay.csv",
            "09_default_by_max_repayment_delay.png",
        ),
        (
            "recent_consecutive_delinquency",
            "Default Risk by Consecutive Recent Delinquency",
            "Consecutive delinquent months from September",
            "default_by_consecutive_delinquency.csv",
            "10_default_by_consecutive_delinquency.png",
        ),
    ]

    print("\n=== REPAYMENT BEHAVIOUR ANALYSIS ===")
    print(f"Development records: {len(df):,}")
    print(f"Overall default rate: {overall_rate:.4f}%")

    for column, title, xlabel, table, figure in analyses:

        summary = summarise_risk(df, column)

        summary.round(4).to_csv(
            TABLE_DIR / table,
            index=False,
        )

        plot_risk(
            summary,
            column,
            title,
            xlabel,
            figure,
            overall_rate,
        )

        print(f"\n=== {title.upper()} ===")
        print(summary.round(2).to_string(index=False))

    monthly = analyse_monthly_delinquency(df)

    monthly.round(4).to_csv(
        TABLE_DIR / "monthly_delinquency_risk.csv",
        index=False,
    )

    plot_monthly_delinquency(monthly)

    print("\n=== MONTHLY DELINQUENCY RISK ===")
    print(monthly.round(2).to_string(index=False))

    interaction = analyse_utilisation_interaction(df)

    interaction.round(4).to_csv(
        TABLE_DIR / "utilisation_delinquency_interaction.csv",
        index=False,
    )

    print("\n=== UTILISATION AND DELINQUENCY INTERACTION ===")
    print(interaction.round(2).to_string(index=False))

    print("\n=== REPAYMENT FEATURES BY OUTCOME ===")

    features = [
        "delinquent_months",
        "max_repayment_delay",
        "mean_repayment_delay",
        "recent_consecutive_delinquency",
        "months_with_status_minus2",
        "months_with_status_zero",
    ]

    print(
        df.groupby(TARGET)[features]
        .mean()
        .round(4)
        .T
        .to_string()
    )

    print("\n=== EXPORT SUMMARY ===")
    print("Tables generated: 6")
    print("Figures generated: 5")
    print("Records removed: 0")
    print("Repayment analysis: PASSED")


if __name__ == "__main__":
    main()
