
"""Tests for feature engineering, preprocessing and validation."""

import json

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from src.feature_config import (
    RAW_FEATURES,
    ENGINEERED_FEATURES,
    FEATURE_SETS,
    EXCLUDED_COLUMNS,
    REPAYMENT_COLUMNS,
    BILL_COLUMNS,
    PAYMENT_COLUMNS,
    get_feature_names,
    get_features_by_type,
    validate_feature_config,
)

from src.feature_engineering import (
    validate_model_inputs,
    engineer_features,
    CreditRiskFeatureTransformer,
)

from src.preprocessing import (
    non_negative_log1p,
    signed_log1p,
    build_preprocessing_pipeline,
    build_model_pipeline,
    get_transformed_feature_names,
    verify_transformed_matrix,
)

from src.partition_integrity import (
    verify_partition_integrity,
)

from src.cross_validation import (
    load_modelling_data,
    generate_cv_folds,
    validate_cv_folds,
    load_frozen_cv_folds,
    verify_cv_integrity,
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------


@pytest.fixture
def synthetic_customer():
    """Customer with independently calculable feature values."""

    values = {
        "credit_limit": 100_000,
    }

    values.update(
        dict(zip(
            REPAYMENT_COLUMNS,
            [2, 1, 0, -2, -1, 3],
        ))
    )

    values.update(
        dict(zip(
            BILL_COLUMNS,
            [120000, 80000, 60000, 40000, 0, -10000],
        ))
    )

    values.update(
        dict(zip(
            PAYMENT_COLUMNS,
            [10000, 5000, 0, 0, 2000, 1000],
        ))
    )

    return pd.DataFrame(
        [values],
        columns=RAW_FEATURES,
        index=[101],
    )


@pytest.fixture(scope="module")
def modelling_data():
    return load_modelling_data()


@pytest.fixture(scope="module")
def frozen_folds(modelling_data):
    X, y, groups, audit = modelling_data

    return load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )


# --------------------------------------------------
# Feature configuration
# --------------------------------------------------


def test_configuration_validation():
    validate_feature_config()


@pytest.mark.parametrize(
    "specification, expected_count",
    [
        ("raw", 19),
        ("reduced", 16),
        ("expanded", 37),
    ],
)
def test_feature_specification_counts(
    specification,
    expected_count,
):
    features = get_feature_names(specification)

    assert len(features) == expected_count
    assert len(features) == len(set(features))


def test_engineered_feature_count():
    assert len(ENGINEERED_FEATURES) == 18


def test_excluded_variables():
    for features in FEATURE_SETS.values():
        assert not set(features).intersection(
            EXCLUDED_COLUMNS
        )


def test_feature_type_coverage():
    for specification in FEATURE_SETS:

        groups = get_features_by_type(specification)

        typed = [
            feature
            for features in groups.values()
            for feature in features
        ]

        assert len(typed) == len(set(typed))

        assert set(typed) == set(
            get_feature_names(specification)
        )


def test_invalid_feature_specification():
    with pytest.raises(ValueError):
        get_feature_names("invalid")


def test_configuration_returns_copy():
    features = get_feature_names("raw")
    features.clear()

    assert len(get_feature_names("raw")) == 19


# --------------------------------------------------
# Mathematical feature correctness
# --------------------------------------------------


def test_utilisation_calculations(synthetic_customer):
    row = engineer_features(synthetic_customer).iloc[0]

    assert row["utilisation_sep"] == pytest.approx(1.2)

    assert row["mean_utilisation"] == pytest.approx(
        2.9 / 6
    )

    assert row["max_utilisation"] == pytest.approx(1.2)

    assert row["utilisation_change"] == pytest.approx(1.3)

    assert row["non_positive_utilisation"] == 0
    assert row["over_limit_months"] == 1


def test_repayment_calculations(synthetic_customer):
    row = engineer_features(synthetic_customer).iloc[0]

    assert row["delinquent_months"] == 3
    assert row["max_repayment_delay"] == 3

    assert row["mean_repayment_delay"] == pytest.approx(1)

    assert row["recent_delinquency"] == 1
    assert row["recent_consecutive_delinquency"] == 2

    assert row["months_with_status_minus2"] == 1
    assert row["months_with_status_zero"] == 1


def test_payment_calculations(synthetic_customer):
    row = engineer_features(synthetic_customer).iloc[0]

    assert row["zero_payment_months"] == 2

    assert row["mean_monthly_payment"] == pytest.approx(
        3000
    )

    assert row["payment_to_credit_limit"] == pytest.approx(
        0.03
    )


def test_bill_amount_change(synthetic_customer):
    row = engineer_features(synthetic_customer).iloc[0]

    assert row["bill_amount_change"] == 130000


def test_non_positive_utilisation_interaction(
    synthetic_customer,
):
    X = synthetic_customer.copy()

    X.loc[:, BILL_COLUMNS] = -1000

    row = engineer_features(X).iloc[0]

    assert row["non_positive_utilisation"] == 1
    assert row["utilisation_delinquency_interaction"] == 1


def test_zero_utilisation_without_delinquency(
    synthetic_customer,
):
    X = synthetic_customer.copy()

    X.loc[:, BILL_COLUMNS] = 0
    X.loc[:, REPAYMENT_COLUMNS] = 0

    row = engineer_features(X).iloc[0]

    assert row["non_positive_utilisation"] == 1
    assert row["delinquent_months"] == 0
    assert row["utilisation_delinquency_interaction"] == 0


def test_exact_credit_limit_boundary(synthetic_customer):
    X = synthetic_customer.copy()

    X.loc[:, BILL_COLUMNS] = 100000

    row = engineer_features(X).iloc[0]

    assert row["mean_utilisation"] == 1
    assert row["over_limit_months"] == 0


def test_full_consecutive_delinquency(synthetic_customer):
    X = synthetic_customer.copy()

    X.loc[:, REPAYMENT_COLUMNS] = 2

    row = engineer_features(X).iloc[0]

    assert row["delinquent_months"] == 6
    assert row["recent_consecutive_delinquency"] == 6


def test_recent_delinquency_boundary(synthetic_customer):
    X = synthetic_customer.copy()

    X["repayment_status_sep"] = -2

    row = engineer_features(X).iloc[0]

    assert row["recent_delinquency"] == 0
    assert row["recent_consecutive_delinquency"] == 0


def test_original_inputs_unchanged(synthetic_customer):
    original = synthetic_customer.copy(deep=True)

    engineer_features(synthetic_customer)

    pd.testing.assert_frame_equal(
        synthetic_customer,
        original,
    )


def test_feature_row_alignment(synthetic_customer):
    result = engineer_features(synthetic_customer)

    assert result.index.equals(synthetic_customer.index)


def test_feature_batch_independence(synthetic_customer):
    first = engineer_features(synthetic_customer)

    second_customer = synthetic_customer.copy()
    second_customer.index = [102]
    second_customer["credit_limit"] = 500000

    combined = pd.concat([
        synthetic_customer,
        second_customer,
    ])

    result = engineer_features(combined)

    pd.testing.assert_frame_equal(
        first,
        result.loc[[101]],
    )


# --------------------------------------------------
# Input validation
# --------------------------------------------------


def test_valid_model_inputs(synthetic_customer):
    validate_model_inputs(synthetic_customer)


def test_invalid_input_type(synthetic_customer):
    with pytest.raises(TypeError):
        validate_model_inputs(
            synthetic_customer.to_numpy()
        )


def test_empty_model_inputs(synthetic_customer):
    with pytest.raises(ValueError):
        validate_model_inputs(
            synthetic_customer.iloc[0:0]
        )


def test_missing_input_column(synthetic_customer):
    X = synthetic_customer.drop(
        columns=["credit_limit"]
    )

    with pytest.raises(ValueError):
        validate_model_inputs(X)


@pytest.mark.parametrize("column", EXCLUDED_COLUMNS)
def test_reject_excluded_input_columns(
    synthetic_customer,
    column,
):
    X = synthetic_customer.assign(**{column: 1})

    with pytest.raises(ValueError):
        validate_model_inputs(X)


def test_duplicate_input_columns(synthetic_customer):
    X = pd.concat(
        [
            synthetic_customer,
            synthetic_customer[["credit_limit"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError):
        validate_model_inputs(X)


@pytest.mark.parametrize(
    "column, value",
    [
        ("credit_limit", 0),
        ("credit_limit", -100),
        ("payment_amount_sep", -1),
        ("repayment_status_sep", 10),
        ("repayment_status_sep", -3),
        ("repayment_status_sep", 1.5),
        ("bill_amount_sep", np.nan),
        ("bill_amount_sep", np.inf),
        ("bill_amount_sep", -np.inf),
        ("credit_limit", "invalid"),
    ],
)
def test_invalid_financial_values(
    synthetic_customer,
    column,
    value,
):
    X = synthetic_customer.copy()

    X[column] = value

    with pytest.raises(ValueError):
        validate_model_inputs(X)


# --------------------------------------------------
# Transformer compatibility
# --------------------------------------------------


@pytest.mark.parametrize(
    "specification",
    ["raw", "reduced", "expanded"],
)
def test_transformer_output(
    synthetic_customer,
    specification,
):
    transformer = CreditRiskFeatureTransformer(
        specification=specification,
    )

    result = transformer.fit_transform(
        synthetic_customer
    )

    expected = get_feature_names(specification)

    assert list(result.columns) == expected

    assert list(
        transformer.get_feature_names_out()
    ) == expected

    assert result.index.equals(
        synthetic_customer.index
    )


def test_transformer_clone():
    original = CreditRiskFeatureTransformer(
        specification="reduced",
    )

    copied = clone(original)

    assert copied.specification == "reduced"
    assert copied is not original


def test_transformer_requires_fitting(synthetic_customer):
    transformer = CreditRiskFeatureTransformer()

    with pytest.raises(NotFittedError):
        transformer.transform(synthetic_customer)


def test_transformer_target_independence(
    synthetic_customer,
):
    transformer = CreditRiskFeatureTransformer()

    first = transformer.fit_transform(
        synthetic_customer,
        np.array([0]),
    )

    second = transformer.fit_transform(
        synthetic_customer,
        np.array([1]),
    )

    pd.testing.assert_frame_equal(first, second)


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------


def test_non_negative_log():
    values = np.array([0, 1, 100])

    np.testing.assert_allclose(
        non_negative_log1p(values),
        np.log1p(values),
    )


def test_non_negative_log_rejects_negative_values():
    with pytest.raises(ValueError):
        non_negative_log1p([-1, 0, 1])


def test_signed_log():
    values = np.array([-100, 0, 100])

    result = signed_log1p(values)

    assert result[0] == pytest.approx(-np.log1p(100))
    assert result[1] == 0
    assert result[2] == pytest.approx(np.log1p(100))


@pytest.mark.parametrize(
    "family",
    ["logistic", "random_forest", "xgboost"],
)
@pytest.mark.parametrize(
    "specification",
    ["raw", "reduced", "expanded"],
)
def test_preprocessing_configurations(
    modelling_data,
    frozen_folds,
    specification,
    family,
):
    X, _, _, _ = modelling_data

    train_idx, val_idx = frozen_folds[0]

    X_train = X.iloc[train_idx[:1000]]
    X_val = X.iloc[val_idx[:300]]

    pipeline = build_preprocessing_pipeline(
        specification=specification,
        model_family=family,
    )

    train_matrix = pipeline.fit_transform(X_train)
    val_matrix = pipeline.transform(X_val)

    names = get_transformed_feature_names(pipeline)

    verify_transformed_matrix(
        train_matrix,
        names,
        expected_rows=len(X_train),
    )

    verify_transformed_matrix(
        val_matrix,
        names,
        expected_rows=len(X_val),
    )

    assert train_matrix.shape[1] == val_matrix.shape[1]


def test_unknown_repayment_category(
    synthetic_customer,
):
    pipeline = build_preprocessing_pipeline(
        specification="raw",
        model_family="logistic",
    )

    pipeline.fit(synthetic_customer)

    unseen = synthetic_customer.copy()
    unseen["repayment_status_sep"] = 9

    result = pipeline.transform(unseen)

    names = get_transformed_feature_names(pipeline)

    positions = [
        i
        for i, name in enumerate(names)
        if name.startswith(
            "categorical__repayment_status_sep_"
        )
    ]

    assert len(positions) > 0
    assert np.all(result[0, positions] == 0)
    assert np.isfinite(result).all()


def test_training_only_scaling(synthetic_customer):
    X_train = pd.concat(
        [synthetic_customer] * 3,
        ignore_index=True,
    )

    X_train["credit_limit"] = [
        10000,
        20000,
        30000,
    ]

    pipeline = build_preprocessing_pipeline(
        specification="raw",
        model_family="logistic",
    )

    pipeline.fit(X_train)

    scaler = (
        pipeline.named_steps["preprocessing"]
        .named_transformers_["log_monetary"]
        .named_steps["scale"]
    )

    expected = np.median(
        np.log1p(X_train["credit_limit"])
    )

    assert scaler.center_[0] == pytest.approx(expected)

    original_center = scaler.center_.copy()
    original_scale = scaler.scale_.copy()

    X_val = synthetic_customer.copy()
    X_val["credit_limit"] = 1000000

    pipeline.transform(X_val)

    np.testing.assert_array_equal(
        scaler.center_,
        original_center,
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        original_scale,
    )


def test_model_pipeline_compatibility(
    modelling_data,
    frozen_folds,
):
    X, y, _, _ = modelling_data

    train_idx, val_idx = frozen_folds[0]

    train_idx = train_idx[:1000]
    val_idx = val_idx[:300]

    pipeline = build_model_pipeline(
        estimator=LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),
        specification="reduced",
        model_family="logistic",
    )

    pipeline.fit(
        X.iloc[train_idx],
        y.iloc[train_idx],
    )

    probabilities = pipeline.predict_proba(
        X.iloc[val_idx]
    )

    assert probabilities.shape == (300, 2)

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(300),
    )


# --------------------------------------------------
# Partition and cross-validation integrity
# --------------------------------------------------


def test_partition_lock():
    metadata = verify_partition_integrity()

    assert metadata["development_records"] == 24000
    assert metadata["test_records"] == 6000
    assert metadata["financial_profile_overlap"] == 0


def test_cv_lock():
    metadata = verify_cv_integrity()

    assert metadata["n_splits"] == 5
    assert metadata["random_state"] == 42


def test_modelling_data_alignment(modelling_data):
    X, y, groups, audit = modelling_data

    assert X.shape == (24000, 19)

    assert len(y) == len(groups) == len(audit) == 24000

    assert X.index.equals(y.index)
    assert X.index.equals(groups.index)
    assert X.index.equals(audit.index)

    assert groups.nunique() == 23368

    assert y.sum() == 5308

    assert not set(X.columns).intersection(
        EXCLUDED_COLUMNS
    )


def test_frozen_fold_coverage(
    modelling_data,
    frozen_folds,
):
    _, y, groups, _ = modelling_data

    summary = validate_cv_folds(
        frozen_folds,
        y,
        groups,
    )

    assert len(summary) == 5

    assert summary["validation_records"].sum() == 24000

    assert summary["validation_defaults"].sum() == 5308

    assert summary["financial_profile_overlap"].sum() == 0


def test_frozen_fold_reproducibility(
    modelling_data,
    frozen_folds,
):
    X, y, groups, _ = modelling_data

    regenerated = generate_cv_folds(
        X,
        y,
        groups,
    )

    for original, repeated in zip(
        frozen_folds,
        regenerated,
    ):
        np.testing.assert_array_equal(
            original[0],
            repeated[0],
        )

        np.testing.assert_array_equal(
            original[1],
            repeated[1],
        )


def test_validation_fold_balance(
    modelling_data,
    frozen_folds,
):
    _, y, _, _ = modelling_data

    for _, val_idx in frozen_folds:

        difference = abs(
            y.iloc[val_idx].mean() - y.mean()
        )

        assert difference <= 0.02


def test_financial_group_isolation(
    modelling_data,
    frozen_folds,
):
    _, _, groups, _ = modelling_data

    for train_idx, val_idx in frozen_folds:

        training_groups = set(groups.iloc[train_idx])
        validation_groups = set(groups.iloc[val_idx])

        assert training_groups.isdisjoint(
            validation_groups
        )


def test_cv_validation_appears_once(
    modelling_data,
    frozen_folds,
):
    X, _, _, _ = modelling_data

    indices = np.concatenate([
        val_idx
        for _, val_idx in frozen_folds
    ])

    np.testing.assert_array_equal(
        np.sort(indices),
        np.arange(len(X)),
    )


def test_modified_partition_lock_rejected(
    tmp_path,
    monkeypatch,
):
    import src.partition_integrity as integrity

    metadata = verify_partition_integrity()

    metadata["files"]["development"]["sha256"] = "0" * 64

    temporary_lock = tmp_path / "partition_lock.json"

    temporary_lock.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        integrity,
        "LOCK_PATH",
        temporary_lock,
    )

    with pytest.raises(ValueError):
        integrity.verify_partition_integrity()


def test_modified_cv_lock_rejected(
    tmp_path,
    monkeypatch,
):
    import src.cross_validation as cv

    metadata = verify_cv_integrity()

    metadata["manifest_sha256"] = "0" * 64

    temporary_lock = tmp_path / "cv_lock.json"

    temporary_lock.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cv,
        "CV_LOCK_PATH",
        temporary_lock,
    )

    with pytest.raises(ValueError):
        cv.verify_cv_integrity()
