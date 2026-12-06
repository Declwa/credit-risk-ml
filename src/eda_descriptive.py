
"""Generate descriptive statistics using development data only."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data/processed/development.csv"
)

TABLE_DIR = PROJECT_ROOT / "outputs/tables"
FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

TARGET = "default_next_month"

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]

FINANCIAL_COLUMNS = [
    "credit_limit",
    *[f"bill_amount_{month}" for month in MONTHS],
    *[f"payment_amount_{month}" for month in MONTHS],
]

COLOURS = ["#35618D", "#D97757"]

sns.set_theme(
    style="whitegrid",
    context="notebook",
)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})


def load_development_data() -> pd.DataFrame:
    """Load the development partition for exploratory analysis."""

    df = pd.read_csv(DATA_PATH)

    if df.shape != (24_000, 25):
        raise ValueError("Unexpected development dataset dimensions.")

    if df.isna().any().any():
        raise ValueError("Unexpected missing values.")

    if not df["customer_id"].is_unique:
        raise ValueError("Duplicate customer identifiers.")

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Unexpected target categories.")

    return df


def create_target_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise default and non-default frequencies."""

    counts = df[TARGET].value_counts().sort_index()

    summary = pd.DataFrame({
        "default_status": counts.index,
        "customer_count": counts.values,
    })

    summary["outcome"] = summary["default_status"].map({
        0: "Non-default",
        1: "Default",
    })

    summary["percentage"] = (
        summary["customer_count"] / len(df) * 100
    ).round(4)

    return summary[
        [
            "default_status",
            "outcome",
            "customer_count",
            "percentage",
        ]
    ]


def create_descriptive_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate financial and demographic summary statistics."""

    columns = ["age", *FINANCIAL_COLUMNS]

    summary = df[columns].describe().T

    summary["median"] = df[columns].median()
    summary["iqr"] = summary["75%"] - summary["25%"]
    summary["skewness"] = df[columns].skew()
    summary["zero_count"] = df[columns].eq(0).sum()
    summary["negative_count"] = df[columns].lt(0).sum()

    summary.index.name = "variable"

    return summary.round(4).reset_index()


def create_outcome_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare financial characteristics by default outcome."""

    summary = (
        df.groupby(TARGET)[FINANCIAL_COLUMNS]
        .agg(["mean", "median", "std"])
        .T
        .reset_index()
    )

    summary.columns = [
        "variable",
        "statistic",
        "non_default",
        "default",
    ]

    return summary.round(4)


def plot_target_distribution(
    summary: pd.DataFrame,
) -> None:
    """Visualise target class balance."""

    fig, ax = plt.subplots(figsize=(8, 5.5))

    bars = ax.bar(
        summary["outcome"],
        summary["customer_count"],
        color=COLOURS,
        width=0.55,
    )

    for bar, count, percentage in zip(
        bars,
        summary["customer_count"],
        summary["percentage"],
    ):
        ax.annotate(
            f"{count:,}\n({percentage:.2f}%)",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )

    ax.set_title(
        "Credit Card Default Distribution",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )

    ax.set_ylabel("Number of customers")

    ax.set_ylim(
        0,
        summary["customer_count"].max() * 1.20,
    )

    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)

    fig.text(
        0.5,
        0.01,
        "Source: UCI Credit Card Clients | "
        "Development dataset (n = 24,000)",
        ha="center",
        fontsize=9,
        color="#666666",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        FIGURE_DIR / "01_target_distribution.png",
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_credit_limit_distribution(
    df: pd.DataFrame,
) -> None:
    """Compare credit limit distributions by outcome."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for outcome, label, colour in [
        (0, "Non-default", COLOURS[0]),
        (1, "Default", COLOURS[1]),
    ]:
        values = df.loc[
            df[TARGET].eq(outcome),
            "credit_limit",
        ]

        sns.histplot(
            x=values,
            bins=range(0, 1_050_001, 50_000),
            stat="probability",
            element="step",
            fill=False,
            linewidth=2,
            color=colour,
            label=label,
            ax=ax,
        )

    ax.set_title(
        "Credit Limit Distribution by Default Outcome",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Credit limit (NTD)")
    ax.set_ylabel("Proportion within outcome group")

    ax.ticklabel_format(
        style="plain",
        axis="x",
    )

    ax.legend(title="Outcome")

    fig.text(
        0.5,
        0.01,
        "Source: UCI Credit Card Clients | "
        "Development dataset",
        ha="center",
        fontsize=9,
        color="#666666",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        FIGURE_DIR / "02_credit_limit_distribution.png",
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def main() -> None:
    """Execute descriptive exploratory analysis."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_development_data()

    target_summary = create_target_summary(df)
    descriptive = create_descriptive_statistics(df)
    outcome_statistics = create_outcome_statistics(df)

    target_summary.to_csv(
        TABLE_DIR / "target_distribution.csv",
        index=False,
    )

    descriptive.to_csv(
        TABLE_DIR / "descriptive_statistics.csv",
        index=False,
    )

    outcome_statistics.to_csv(
        TABLE_DIR / "financial_statistics_by_outcome.csv",
        index=False,
    )

    plot_target_distribution(target_summary)
    plot_credit_limit_distribution(df)

    print("\n=== DEVELOPMENT DATASET ===")
    print(f"Records: {len(df):,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Missing values: {df.isna().sum().sum():,}")

    print("\n=== TARGET DISTRIBUTION ===")
    print(target_summary.to_string(index=False))

    print("\n=== DESCRIPTIVE STATISTICS ===")

    print(
        descriptive[
            [
                "variable",
                "mean",
                "median",
                "std",
                "min",
                "max",
                "skewness",
            ]
        ].to_string(index=False)
    )

    print("\n=== CREDIT LIMIT BY DEFAULT OUTCOME ===")

    print(
        df.groupby(TARGET)["credit_limit"]
        .agg(["count", "mean", "median", "std"])
        .round(2)
        .to_string()
    )

    print("\n=== EXPORTED TABLES ===")
    print("target_distribution.csv")
    print("descriptive_statistics.csv")
    print("financial_statistics_by_outcome.csv")

    print("\n=== EXPORTED FIGURES ===")
    print("01_target_distribution.png")
    print("02_credit_limit_distribution.png")

    print("\nDescriptive analysis: PASSED")


if __name__ == "__main__":
    main()
