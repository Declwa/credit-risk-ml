
"""Automated tests for dataset partitioning and exploratory analysis."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.split_data import (
    get_predictor_columns,
    create_profile_groups,
    partition_dataset,
)

from src.eda_descriptive import (
    load_development_data,
    create_target_summary,
    create_descriptive_statistics,
    create_outcome_statistics,
)

from src.eda_credit_utilisation import (
    calculate_utilisation,
    summarise_default_risk,
    CREDIT_LIMIT_BINS,
    CREDIT_LIMIT_LABELS,
    UTILISATION_BINS,
    UTILISATION_LABELS,
)

from src.eda_repayment import (
    calculate_repayment_features,
    analyse_monthly_delinquency,
    analyse_utilisation_interaction,
)

from src.eda_financial import (
    calculate_financial_features,
    calculate_correlations,
    calculate_target_correlations,
    identify_high_correlations,
    signed_log1p,
    RAW_PREDICTORS,
    ENGINEERED_PREDICTORS,
)

from src.eda_demographics import (
    prepare_demographics,
    summarise_demographic_risk,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

TARGET = "default_next_month"


@pytest.fixture(scope="module")
def source():
    return pd.read_csv(
        DATA_DIR / "credit_card_default.csv"
    )


@pytest.fixture(scope="module")
def development():
    return load_development_data()


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(
        DATA_DIR / "split_manifest.csv"
    )


@pytest.fixture(scope="module")
def engineered(development):
    result = calculate_utilisation(development)
    result = calculate_repayment_features(result)
    result = calculate_financial_features(result)
    return result


# --------------------------------------------------
# Dataset partitioning and leakage prevention
# --------------------------------------------------


def test_partition_sizes(manifest):
    assert manifest["partition"].value_counts().to_dict() == {
        "development": 24000,
        "test": 6000,
    }


def test_manifest_unique_ids(manifest):
    assert manifest["customer_id"].is_unique


def test_manifest_record_preservation(source, manifest):
    assert set(source["customer_id"]) == set(
        manifest["customer_id"]
    )


def test_no_profile_leakage(manifest):
    counts = manifest.groupby(
        "profile_group"
    )["partition"].nunique()

    assert counts.max() == 1


def test_primary_predictor_exclusions(source):
    predictors = get_predictor_columns(source)

    assert len(predictors) == 19

    excluded = {
        "customer_id",
        TARGET,
        "sex",
        "education",
        "marriage",
        "age",
    }

    assert not excluded.intersection(predictors)


def test_financial_profile_count(source):
    predictors = get_predictor_columns(source)

    groups = create_profile_groups(source, predictors)

    assert groups.nunique() == 29183


def test_partition_reproducibility(source, manifest):
    _, _, regenerated = partition_dataset(source)

    expected = manifest.sort_values(
        "customer_id"
    ).reset_index(drop=True)

    actual = regenerated.sort_values(
        "customer_id"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
    )


def test_development_manifest_alignment(
    development,
    manifest,
):
    expected = manifest.loc[
        manifest["partition"].eq("development"),
        "customer_id",
    ]

    assert set(development["customer_id"]) == set(expected)


# --------------------------------------------------
# Descriptive statistics
# --------------------------------------------------


def test_development_dimensions(development):
    assert development.shape == (24000, 25)


def test_development_target_distribution(development):
    assert development[TARGET].value_counts().to_dict() == {
        0: 18692,
        1: 5308,
    }


def test_target_summary(development):
    summary = create_target_summary(development)

    assert summary["customer_count"].sum() == 24000
    assert summary["percentage"].sum() == pytest.approx(100)


def test_descriptive_statistics(development):
    summary = create_descriptive_statistics(development)

    assert len(summary) == 14
    assert summary["count"].eq(24000).all()
    assert summary["iqr"].ge(0).all()


def test_outcome_statistics(development):
    summary = create_outcome_statistics(development)

    assert len(summary) == 39
    assert not summary.isna().any().any()


# --------------------------------------------------
# Credit utilisation
# --------------------------------------------------


def test_utilisation_formula(development, engineered):
    expected = (
        development["bill_amount_sep"]
        / development["credit_limit"]
    )

    np.testing.assert_allclose(
        engineered["utilisation_sep"],
        expected,
    )


def test_mean_utilisation(engineered):
    columns = [
        f"utilisation_{month}"
        for month in ["sep", "aug", "jul", "jun", "may", "apr"]
    ]

    np.testing.assert_allclose(
        engineered["mean_utilisation"],
        engineered[columns].mean(axis=1),
    )


def test_maximum_utilisation(engineered):
    assert (
        engineered["max_utilisation"]
        >= engineered["mean_utilisation"] - 1e-12
    ).all()


def test_credit_limit_band_coverage(development):
    summary = summarise_default_risk(
        development,
        "credit_limit",
        CREDIT_LIMIT_BINS,
        CREDIT_LIMIT_LABELS,
    )

    assert summary["customers"].sum() == 24000
    assert summary["defaults"].sum() == 5308


def test_utilisation_band_coverage(engineered):
    summary = summarise_default_risk(
        engineered,
        "mean_utilisation",
        UTILISATION_BINS,
        UTILISATION_LABELS,
    )

    assert summary["customers"].sum() == 24000
    assert summary["defaults"].sum() == 5308


def test_confidence_interval_bounds(engineered):
    summary = summarise_default_risk(
        engineered,
        "mean_utilisation",
        UTILISATION_BINS,
        UTILISATION_LABELS,
    )

    rates = summary["default_rate_percent"]

    assert summary["ci_lower_percent"].ge(0).all()
    assert summary["ci_upper_percent"].le(100).all()
    assert (summary["ci_lower_percent"] <= rates).all()
    assert (summary["ci_upper_percent"] >= rates).all()


# --------------------------------------------------
# Repayment behaviour
# --------------------------------------------------


def test_delinquent_month_range(engineered):
    assert engineered["delinquent_months"].between(0, 6).all()


def test_consecutive_delinquency_range(engineered):
    assert (
        engineered["recent_consecutive_delinquency"]
        .between(0, 6)
        .all()
    )

    assert (
        engineered["recent_consecutive_delinquency"]
        <= engineered["delinquent_months"]
    ).all()


def test_repayment_delay_non_negative(engineered):
    assert engineered["max_repayment_delay"].ge(0).all()
    assert engineered["mean_repayment_delay"].ge(0).all()


def test_monthly_delinquency_coverage(engineered):
    summary = analyse_monthly_delinquency(engineered)

    assert len(summary) == 12

    assert (
        summary.groupby("month")["customers"]
        .sum()
        .eq(24000)
        .all()
    )


def test_utilisation_interaction_coverage(engineered):
    summary = analyse_utilisation_interaction(engineered)

    assert summary["customers"].sum() == 24000
    assert summary["defaults"].sum() == 5308


# --------------------------------------------------
# Financial features and correlations
# --------------------------------------------------


def test_zero_payment_range(engineered):
    assert engineered["zero_payment_months"].between(0, 6).all()


def test_payment_aggregation(engineered):
    np.testing.assert_allclose(
        engineered["total_payments"],
        engineered["mean_monthly_payment"] * 6,
    )


def test_engineered_feature_integrity(engineered):
    columns = RAW_PREDICTORS + ENGINEERED_PREDICTORS

    assert len(columns) == 34

    assert np.isfinite(
        engineered[columns].to_numpy()
    ).all()


def test_signed_log_transformation():
    values = pd.Series([-100, 0, 100])

    transformed = signed_log1p(values)

    assert transformed.iloc[0] < 0
    assert transformed.iloc[1] == 0
    assert transformed.iloc[2] > 0

    assert transformed.iloc[0] == pytest.approx(
        -transformed.iloc[2]
    )


def test_correlation_matrix_integrity(engineered):
    pearson, spearman = calculate_correlations(engineered)

    for matrix in [pearson, spearman]:
        assert matrix.shape == (34, 34)

        np.testing.assert_allclose(
            matrix.to_numpy(),
            matrix.to_numpy().T,
        )

        np.testing.assert_allclose(
            np.diag(matrix),
            np.ones(34),
        )


def test_exact_payment_redundancy(engineered):
    correlation = engineered[
        ["total_payments", "mean_monthly_payment"]
    ].corr(method="spearman")

    assert correlation.iloc[0, 1] == pytest.approx(1)


def test_high_correlation_threshold(engineered):
    _, spearman = calculate_correlations(engineered)

    summary = identify_high_correlations(spearman)

    assert len(summary) == 19

    assert summary["absolute_correlation"].ge(0.85).all()


def test_target_correlation_ranking(engineered):
    summary = calculate_target_correlations(engineered)

    assert len(summary) == 34

    assert summary["absolute_spearman"].is_monotonic_decreasing


# --------------------------------------------------
# Demographic analysis
# --------------------------------------------------


def test_demographic_mapping(development):
    result = prepare_demographics(development)

    columns = [
        "sex_group",
        "education_group",
        "marriage_group",
        "age_group",
    ]

    assert not result[columns].isna().any().any()


def test_demographic_group_coverage(development):
    result = prepare_demographics(development)

    for column in [
        "sex_group",
        "age_group",
        "education_group",
        "marriage_group",
    ]:
        summary = summarise_demographic_risk(
            result,
            [column],
        )

        assert summary["customers"].sum() == 24000
        assert summary["defaults"].sum() == 5308


def test_intersectional_group_coverage(development):
    result = prepare_demographics(development)

    summary = summarise_demographic_risk(
        result,
        ["age_group", "sex_group"],
    )

    assert summary["customers"].sum() == 24000
    assert len(summary) == 10


# --------------------------------------------------
# Output verification
# --------------------------------------------------


def test_split_summary():
    summary = json.loads(
        (TABLE_DIR / "split_summary.json")
        .read_text(encoding="utf-8")
    )

    assert summary["customer_id_overlap"] == 0
    assert summary["financial_profile_overlap"] == 0
    assert summary["records_removed"] == 0


def test_eda_figures():
    for number in range(1, 22):
        matches = list(
            FIGURE_DIR.glob(f"{number:02d}_*.png")
        )

        assert len(matches) == 1
        assert matches[0].stat().st_size > 0


def test_eda_tables():
    expected = [
        "target_distribution.csv",
        "descriptive_statistics.csv",
        "financial_statistics_by_outcome.csv",
        "default_by_credit_limit.csv",
        "default_by_recent_utilisation.csv",
        "default_by_mean_utilisation.csv",
        "default_by_max_utilisation.csv",
        "utilisation_by_outcome.csv",
        "default_by_repayment_status.csv",
        "default_by_delinquent_months.csv",
        "default_by_max_repayment_delay.csv",
        "default_by_consecutive_delinquency.csv",
        "monthly_delinquency_risk.csv",
        "utilisation_delinquency_interaction.csv",
        "pearson_correlations.csv",
        "spearman_correlations.csv",
        "highly_correlated_features.csv",
        "target_correlations.csv",
        "default_by_zero_payment_months.csv",
        "default_by_sex.csv",
        "default_by_age.csv",
        "default_by_education.csv",
        "default_by_marriage.csv",
        "default_by_age_and_sex.csv",
        "demographic_outcome_disparities.csv",
    ]

    for filename in expected:
        path = TABLE_DIR / filename

        assert path.is_file()
        assert not pd.read_csv(path).empty
