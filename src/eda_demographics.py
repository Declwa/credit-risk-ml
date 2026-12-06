
"""Explore demographic representation and observed default disparities."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.proportion import proportion_confint

from src.eda_descriptive import load_development_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"
FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

TARGET = "default_next_month"

MIN_GROUP_SIZE = 100

SEX_MAPPING = {
    1: "Male",
    2: "Female",
}

EDUCATION_MAPPING = {
    0: "Unknown",
    1: "Graduate school",
    2: "University",
    3: "High school",
    4: "Other",
}

MARRIAGE_MAPPING = {
    0: "Unknown",
    1: "Married",
    2: "Single",
    3: "Other",
}

AGE_BINS = [
    18, 30, 40, 50, 60, np.inf
]

AGE_LABELS = [
    "18-29",
    "30-39",
    "40-49",
    "50-59",
    "60+",
]

BLUE = "#35618D"
ORANGE = "#D97757"


def prepare_demographics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Create interpretable demographic categories."""

    result = df.copy()

    result["sex_group"] = result["sex"].map(
        SEX_MAPPING
    )

    result["education_group"] = result["education"].map(
        EDUCATION_MAPPING
    )

    result["marriage_group"] = result["marriage"].map(
        MARRIAGE_MAPPING
    )

    result["age_group"] = pd.cut(
        result["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    columns = [
        "sex_group",
        "education_group",
        "marriage_group",
        "age_group",
    ]

    if result[columns].isna().any().any():
        raise ValueError(
            "Demographic mapping introduced missing values."
        )

    return result


def summarise_demographic_risk(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Summarise representation and observed default rates."""

    summary = (
        df.groupby(columns, observed=True)[TARGET]
        .agg(
            customers="size",
            defaults="sum",
        )
        .reset_index()
    )

    if summary["customers"].sum() != len(df):
        raise ValueError(
            "Demographic summary excluded customer records."
        )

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
        summary["defaults"].to_numpy(),
        summary["customers"].to_numpy(),
        alpha=0.05,
        method="wilson",
    )

    summary["ci_lower_percent"] = lower * 100
    summary["ci_upper_percent"] = upper * 100

    overall_rate = df[TARGET].mean() * 100

    summary["difference_vs_overall_pp"] = (
        summary["default_rate_percent"] - overall_rate
    )

    summary["relative_risk_vs_overall"] = (
        summary["default_rate_percent"] / overall_rate
    )

    summary["small_group"] = (
        summary["customers"] < MIN_GROUP_SIZE
    )

    return summary


def calculate_observed_disparity(
    summary: pd.DataFrame,
    attribute: str,
) -> dict:
    """Compare observed outcome rates in adequately sized groups."""

    eligible = summary.loc[
        ~summary["small_group"]
    ].copy()

    if len(eligible) < 2:
        raise ValueError(
            "Insufficient groups for disparity analysis."
        )

    highest = eligible.loc[
        eligible["default_rate_percent"].idxmax()
    ]

    lowest = eligible.loc[
        eligible["default_rate_percent"].idxmin()
    ]

    low_rate = lowest["default_rate_percent"]
    high_rate = highest["default_rate_percent"]

    return {
        "attribute": attribute,
        "eligible_groups": len(eligible),
        "excluded_small_groups": int(
            summary["small_group"].sum()
        ),
        "highest_rate_group": str(highest[attribute]),
        "highest_default_rate_percent": high_rate,
        "lowest_rate_group": str(lowest[attribute]),
        "lowest_default_rate_percent": low_rate,
        "absolute_gap_pp": high_rate - low_rate,
        "rate_ratio": (
            high_rate / low_rate
            if low_rate > 0
            else np.nan
        ),
    }


def plot_demographic_risk(
    summary: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    overall_rate: float,
) -> None:
    """Visualise observed subgroup default rates."""

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = np.arange(len(summary))

    rates = summary[
        "default_rate_percent"
    ].to_numpy()

    errors = np.maximum(
        0,
        np.vstack([
            rates - summary["ci_lower_percent"].to_numpy(),
            summary["ci_upper_percent"].to_numpy() - rates,
        ]),
    )

    colours = [
        "#A0A0A0" if small
        else ORANGE if rate > overall_rate
        else BLUE
        for rate, small in zip(
            rates,
            summary["small_group"],
        )
    ]

    ax.bar(
        positions,
        rates,
        color=colours,
        width=0.65,
        yerr=errors,
        capsize=5,
    )

    ax.axhline(
        overall_rate,
        linestyle="--",
        color="#555555",
        label=f"Overall default rate: {overall_rate:.2f}%",
    )

    for position, rate, upper, count, small in zip(
        positions,
        rates,
        summary["ci_upper_percent"],
        summary["customers"],
        summary["small_group"],
    ):

        label = f"{rate:.1f}%\nn={count:,}"

        if small:
            label += "*"

        ax.annotate(
            label,
            xy=(position, upper),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        summary[column].astype(str),
        rotation=15,
        ha="right",
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=18,
    )

    ax.set_ylabel("Observed default rate (%)")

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
        "Development dataset | Wilson 95% intervals | "
        "* Groups with fewer than 100 customers",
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


def plot_intersectional_risk(
    summary: pd.DataFrame,
) -> None:
    """Visualise default rates by age and recorded sex."""

    rates = summary.pivot(
        index="age_group",
        columns="sex_group",
        values="default_rate_percent",
    )

    counts = summary.pivot(
        index="age_group",
        columns="sex_group",
        values="customers",
    )

    rates = rates.reindex(
        index=AGE_LABELS,
        columns=["Male", "Female"],
    )

    counts = counts.reindex_like(rates)

    annotations = pd.DataFrame(
        "",
        index=rates.index,
        columns=rates.columns,
    )

    for age_group in rates.index:

        for sex_group in rates.columns:

            rate = rates.loc[age_group, sex_group]
            count = counts.loc[age_group, sex_group]

            if pd.notna(rate) and pd.notna(count):
                annotations.loc[age_group, sex_group] = (
                    f"{rate:.1f}%\nn={int(count):,}"
                )

    mask = (
        counts.lt(MIN_GROUP_SIZE)
        | rates.isna()
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        rates,
        mask=mask,
        annot=annotations,
        fmt="",
        cmap="YlOrRd",
        linewidths=1,
        vmin=0,
        vmax=100,
        cbar_kws={
            "label": "Observed default rate (%)"
        },
        ax=ax,
    )

    ax.set_title(
        "Observed Default Risk by Age and Sex",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Recorded sex")
    ax.set_ylabel("Age group")

    fig.text(
        0.5,
        0.01,
        "Development dataset | "
        "Groups with fewer than 100 customers masked",
        ha="center",
        fontsize=9,
        color="#666666",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        FIGURE_DIR / "21_intersectional_default_risk.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def main() -> None:
    """Execute demographic and fairness-oriented EDA."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_development_data()

    df = prepare_demographics(df)

    overall_rate = df[TARGET].mean() * 100

    analyses = [
        (
            "sex_group",
            "Default Risk by Recorded Sex",
            "default_by_sex.csv",
            "17_default_by_sex.png",
        ),
        (
            "age_group",
            "Default Risk by Age Group",
            "default_by_age.csv",
            "18_default_by_age.png",
        ),
        (
            "education_group",
            "Default Risk by Education",
            "default_by_education.csv",
            "19_default_by_education.png",
        ),
        (
            "marriage_group",
            "Default Risk by Marital Status",
            "default_by_marriage.csv",
            "20_default_by_marriage.png",
        ),
    ]

    disparities = []

    print("\n=== DEMOGRAPHIC ANALYSIS ===")
    print(f"Development records: {len(df):,}")
    print(f"Overall default rate: {overall_rate:.4f}%")
    print(f"Minimum comparison group size: {MIN_GROUP_SIZE}")

    for column, title, table, figure in analyses:

        summary = summarise_demographic_risk(
            df,
            [column],
        )

        summary.round(4).to_csv(
            TABLE_DIR / table,
            index=False,
        )

        plot_demographic_risk(
            summary,
            column,
            title,
            figure,
            overall_rate,
        )

        disparities.append(
            calculate_observed_disparity(
                summary,
                column,
            )
        )

        print(f"\n=== {title.upper()} ===")

        print(
            summary[
                [
                    column,
                    "customers",
                    "defaults",
                    "population_share_percent",
                    "default_rate_percent",
                    "ci_lower_percent",
                    "ci_upper_percent",
                    "small_group",
                ]
            ].round(2).to_string(index=False)
        )

    intersectional = summarise_demographic_risk(
        df,
        ["age_group", "sex_group"],
    )

    intersectional.round(4).to_csv(
        TABLE_DIR / "default_by_age_and_sex.csv",
        index=False,
    )

    plot_intersectional_risk(intersectional)

    disparity_summary = pd.DataFrame(disparities)

    disparity_summary.round(4).to_csv(
        TABLE_DIR / "demographic_outcome_disparities.csv",
        index=False,
    )

    print("\n=== INTERSECTIONAL DEFAULT RISK ===")

    print(
        intersectional[
            [
                "age_group",
                "sex_group",
                "customers",
                "defaults",
                "default_rate_percent",
                "small_group",
            ]
        ].round(2).to_string(index=False)
    )

    print("\n=== OBSERVED DEMOGRAPHIC DISPARITIES ===")

    print(
        disparity_summary.round(4).to_string(index=False)
    )

    print("\n=== EXPORT SUMMARY ===")
    print("Tables generated: 6")
    print("Figures generated: 5")
    print("Records removed: 0")
    print("Demographic analysis: PASSED")


if __name__ == "__main__":
    main()
