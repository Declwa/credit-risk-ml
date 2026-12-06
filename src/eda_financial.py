
"""Analyse financial distributions and predictor correlations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.eda_descriptive import load_development_data
from src.eda_credit_utilisation import calculate_utilisation
from src.eda_repayment import calculate_repayment_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"
FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

TARGET = "default_next_month"

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]

BILL_COLUMNS = [
    f"bill_amount_{month}" for month in MONTHS
]

PAYMENT_COLUMNS = [
    f"payment_amount_{month}" for month in MONTHS
]

REPAYMENT_COLUMNS = [
    f"repayment_status_{month}" for month in MONTHS
]

RAW_PREDICTORS = [
    "credit_limit",
    *REPAYMENT_COLUMNS,
    *BILL_COLUMNS,
    *PAYMENT_COLUMNS,
]

ENGINEERED_PREDICTORS = [
    "utilisation_sep",
    "mean_utilisation",
    "max_utilisation",
    "utilisation_change",
    "delinquent_months",
    "max_repayment_delay",
    "mean_repayment_delay",
    "recent_consecutive_delinquency",
    "months_with_status_minus2",
    "months_with_status_zero",
    "zero_payment_months",
    "mean_monthly_payment",
    "total_payments",
    "total_bill_amount",
    "payment_to_credit_limit",
]

BLUE = "#35618D"
ORANGE = "#D97757"


def calculate_financial_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate exploratory financial features."""

    result = df.copy()

    result["zero_payment_months"] = (
        result[PAYMENT_COLUMNS].eq(0).sum(axis=1)
    )

    result["mean_monthly_payment"] = (
        result[PAYMENT_COLUMNS].mean(axis=1)
    )

    result["total_payments"] = (
        result[PAYMENT_COLUMNS].sum(axis=1)
    )

    result["total_bill_amount"] = (
        result[BILL_COLUMNS].sum(axis=1)
    )

    result["payment_to_credit_limit"] = (
        result["mean_monthly_payment"]
        / result["credit_limit"]
    )

    return result


def signed_log1p(values):
    """Apply a signed logarithmic transformation."""

    return np.sign(values) * np.log1p(np.abs(values))


def calculate_correlations(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate Pearson and Spearman correlation matrices."""

    columns = RAW_PREDICTORS + ENGINEERED_PREDICTORS

    pearson = df[columns].corr(method="pearson")
    spearman = df[columns].corr(method="spearman")

    return pearson, spearman


def identify_high_correlations(
    matrix: pd.DataFrame,
    threshold: float = 0.85,
) -> pd.DataFrame:
    """Identify strongly correlated predictor pairs."""

    records = []

    for i, first in enumerate(matrix.columns):

        for second in matrix.columns[i + 1:]:

            correlation = matrix.loc[first, second]

            if abs(correlation) >= threshold:
                records.append({
                    "variable_1": first,
                    "variable_2": second,
                    "correlation": correlation,
                    "absolute_correlation": abs(correlation),
                })

    return pd.DataFrame(
        records,
        columns=[
            "variable_1",
            "variable_2",
            "correlation",
            "absolute_correlation",
        ],
    ).sort_values(
        "absolute_correlation",
        ascending=False,
    )


def calculate_target_correlations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Rank univariate associations with the binary target."""

    columns = RAW_PREDICTORS + ENGINEERED_PREDICTORS

    summary = pd.DataFrame({
        "pearson": df[columns].corrwith(
            df[TARGET],
            method="pearson",
        ),
        "spearman": df[columns].corrwith(
            df[TARGET],
            method="spearman",
        ),
    })

    summary["absolute_spearman"] = (
        summary["spearman"].abs()
    )

    summary.index.name = "variable"

    return (
        summary.reset_index()
        .sort_values("absolute_spearman", ascending=False)
        .reset_index(drop=True)
    )


def summarise_zero_payments(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate default rates by zero-payment frequency."""

    summary = (
        df.groupby("zero_payment_months")[TARGET]
        .agg(customers="size", defaults="sum")
        .reset_index()
    )

    summary["default_rate_percent"] = (
        summary["defaults"]
        / summary["customers"]
        * 100
    )

    if summary["customers"].sum() != len(df):
        raise ValueError("Payment summary excluded records.")

    return summary


def plot_correlation_matrix(
    matrix: pd.DataFrame,
    title: str,
    filename: str,
) -> None:
    """Plot the raw predictor correlation matrix."""

    matrix = matrix.loc[
        RAW_PREDICTORS,
        RAW_PREDICTORS,
    ]

    mask = np.triu(
        np.ones_like(matrix, dtype=bool),
        k=1,
    )

    fig, ax = plt.subplots(figsize=(13, 11))

    sns.heatmap(
        matrix,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=20,
    )

    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_target_correlations(
    summary: pd.DataFrame,
) -> None:
    """Visualise the strongest Spearman associations."""

    top = summary.head(20).sort_values("spearman")

    colours = [
        ORANGE if value > 0 else BLUE
        for value in top["spearman"]
    ]

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        top["variable"],
        top["spearman"],
        color=colours,
    )

    ax.axvline(0, color="#555555", linewidth=1)

    ax.set_title(
        "Strongest Univariate Associations with Default",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Spearman correlation coefficient")
    ax.grid(axis="y", visible=False)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "14_target_correlations.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_financial_distributions(
    df: pd.DataFrame,
) -> None:
    """Examine representative transformed financial variables."""

    variables = [
        ("credit_limit", "Credit limit"),
        ("bill_amount_sep", "September bill amount"),
        ("payment_amount_sep", "September payment amount"),
        ("mean_monthly_payment", "Mean monthly payment"),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
    )

    for ax, (column, title) in zip(
        axes.flat,
        variables,
    ):

        transformed = signed_log1p(df[column])

        bins = np.histogram_bin_edges(
            transformed,
            bins=45,
        )

        for outcome, label, colour in [
            (0, "Non-default", BLUE),
            (1, "Default", ORANGE),
        ]:

            values = transformed.loc[
                df[TARGET].eq(outcome)
            ]

            sns.histplot(
                x=values,
                bins=bins,
                stat="probability",
                element="step",
                fill=False,
                linewidth=1.7,
                color=colour,
                label=label,
                ax=ax,
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Signed log1p amount")
        ax.set_ylabel("Proportion")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Transformed Financial Distributions by Outcome",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(
        FIGURE_DIR / "15_financial_distributions.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_zero_payment_risk(
    summary: pd.DataFrame,
    overall_rate: float,
) -> None:
    """Plot default risk by number of zero-payment months."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    rates = summary["default_rate_percent"]

    bars = ax.bar(
        summary["zero_payment_months"],
        rates,
        color=[
            ORANGE if rate > overall_rate else BLUE
            for rate in rates
        ],
    )

    for bar, rate, count in zip(
        bars,
        rates,
        summary["customers"],
    ):
        ax.annotate(
            f"{rate:.1f}%\nn={count:,}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                rate,
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.axhline(
        overall_rate,
        linestyle="--",
        color="#555555",
        label=f"Overall: {overall_rate:.2f}%",
    )

    ax.set_title(
        "Default Risk by Zero-Payment Frequency",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Number of zero-payment months")
    ax.set_ylabel("Default rate (%)")
    ax.set_xticks(range(7))
    ax.set_ylim(0, max(rates.max(), overall_rate) * 1.30)
    ax.legend()
    ax.grid(axis="x", visible=False)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "16_zero_payment_risk.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def main() -> None:
    """Execute financial exploratory analysis."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_development_data()

    df = calculate_utilisation(df)
    df = calculate_repayment_features(df)
    df = calculate_financial_features(df)

    predictors = RAW_PREDICTORS + ENGINEERED_PREDICTORS

    if not np.isfinite(df[predictors].to_numpy()).all():
        raise ValueError("Invalid financial feature values.")

    pearson, spearman = calculate_correlations(df)

    pearson.round(4).to_csv(
        TABLE_DIR / "pearson_correlations.csv"
    )

    spearman.round(4).to_csv(
        TABLE_DIR / "spearman_correlations.csv"
    )

    high_correlations = identify_high_correlations(
        spearman
    )

    high_correlations.round(4).to_csv(
        TABLE_DIR / "highly_correlated_features.csv",
        index=False,
    )

    target_correlations = calculate_target_correlations(df)

    target_correlations.round(4).to_csv(
        TABLE_DIR / "target_correlations.csv",
        index=False,
    )

    zero_payments = summarise_zero_payments(df)

    zero_payments.round(4).to_csv(
        TABLE_DIR / "default_by_zero_payment_months.csv",
        index=False,
    )

    plot_correlation_matrix(
        pearson,
        "Pearson Correlations: Original Predictors",
        "12_pearson_correlations.png",
    )

    plot_correlation_matrix(
        spearman,
        "Spearman Correlations: Original Predictors",
        "13_spearman_correlations.png",
    )

    plot_target_correlations(target_correlations)

    plot_financial_distributions(df)

    plot_zero_payment_risk(
        zero_payments,
        df[TARGET].mean() * 100,
    )

    print("\n=== FINANCIAL ANALYSIS ===")
    print(f"Development records: {len(df):,}")
    print(f"Original predictors: {len(RAW_PREDICTORS)}")
    print(f"Exploratory features: {len(ENGINEERED_PREDICTORS)}")
    print(f"Total features analysed: {len(predictors)}")

    print("\n=== TOP 20 TARGET CORRELATIONS ===")

    print(
        target_correlations.head(20)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== STRONGLY CORRELATED PREDICTOR PAIRS ===")
    print("Absolute Spearman threshold: 0.85")
    print(f"Total pairs: {len(high_correlations)}")

    print(
        high_correlations.head(25)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== DEFAULT RISK BY ZERO-PAYMENT MONTHS ===")

    print(
        zero_payments.round(2).to_string(index=False)
    )

    print("\n=== FINANCIAL FEATURES BY OUTCOME ===")

    features = [
        "zero_payment_months",
        "mean_monthly_payment",
        "total_payments",
        "total_bill_amount",
        "payment_to_credit_limit",
    ]

    print(
        df.groupby(TARGET)[features]
        .agg(["mean", "median"])
        .T
        .round(4)
        .to_string()
    )

    print("\n=== EXPORT SUMMARY ===")
    print("Tables generated: 5")
    print("Figures generated: 5")
    print("Records removed: 0")
    print("Financial analysis: PASSED")


if __name__ == "__main__":
    main()
