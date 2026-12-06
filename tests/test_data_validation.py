
"""Automated tests for dataset validation and preprocessing."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.validate_data import (
    EXPECTED_COLUMNS,
    REPAYMENT_COLUMNS,
    PAYMENT_COLUMNS,
    validate_dataset,
    audit_dataset,
)

from src.prepare_data import (
    COLUMN_MAPPING,
    prepare_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "data/raw/credit_card_default.xls"

PROCESSED_PATH = (
    PROJECT_ROOT / "data/processed/credit_card_default.csv"
)

METADATA_PATH = (
    PROJECT_ROOT / "outputs/tables/dataset_metadata.json"
)


@pytest.fixture(scope="module")
def raw_data():
    """Load the original dataset once per test module."""
    return pd.read_excel(
        RAW_PATH,
        header=1,
        engine="calamine",
    )


@pytest.fixture(scope="module")
def processed_data():
    """Load the processed analytical dataset."""
    return pd.read_csv(PROCESSED_PATH)


@pytest.fixture(scope="module")
def metadata():
    """Load the generated dataset metadata."""
    return json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )


# --------------------------------------------------
# File availability
# --------------------------------------------------


def test_raw_file_exists():
    assert RAW_PATH.is_file()
    assert RAW_PATH.stat().st_size > 0


def test_processed_file_exists():
    assert PROCESSED_PATH.is_file()
    assert PROCESSED_PATH.stat().st_size > 0


def test_metadata_file_exists():
    assert METADATA_PATH.is_file()


# --------------------------------------------------
# Raw dataset validation
# --------------------------------------------------


def test_raw_dimensions(raw_data):
    assert raw_data.shape == (30_000, 25)


def test_raw_schema(raw_data):
    assert list(raw_data.columns) == EXPECTED_COLUMNS


def test_raw_missing_values(raw_data):
    assert not raw_data.isna().any().any()


def test_raw_unique_ids(raw_data):
    assert raw_data["ID"].is_unique


def test_raw_duplicate_rows(raw_data):
    assert not raw_data.duplicated().any()


def test_credit_limits(raw_data):
    assert raw_data["LIMIT_BAL"].gt(0).all()


def test_repayment_codes(raw_data):
    assert (
        raw_data[REPAYMENT_COLUMNS]
        .isin(range(-2, 10))
        .all()
        .all()
    )


def test_payment_amounts(raw_data):
    assert raw_data[PAYMENT_COLUMNS].ge(0).all().all()


def test_raw_target_distribution(raw_data):
    assert (
        raw_data["default payment next month"]
        .value_counts()
        .to_dict()
        == {0: 23364, 1: 6636}
    )


def test_complete_raw_validation(raw_data):
    validate_dataset(raw_data)


# --------------------------------------------------
# Preprocessing integrity
# --------------------------------------------------


def test_processed_dimensions(processed_data):
    assert processed_data.shape == (30_000, 25)


def test_processed_schema(processed_data):
    expected = [
        COLUMN_MAPPING[column]
        for column in EXPECTED_COLUMNS
    ]

    assert list(processed_data.columns) == expected


def test_processed_missing_values(processed_data):
    assert not processed_data.isna().any().any()


def test_processed_unique_ids(processed_data):
    assert processed_data["customer_id"].is_unique


def test_customer_id_preservation(raw_data, processed_data):
    pd.testing.assert_series_equal(
        raw_data["ID"],
        processed_data["customer_id"],
        check_names=False,
    )


def test_target_preservation(raw_data, processed_data):
    pd.testing.assert_series_equal(
        raw_data["default payment next month"],
        processed_data["default_next_month"],
        check_names=False,
    )


def test_education_standardisation(processed_data):
    assert processed_data["education"].isin(range(5)).all()
    assert processed_data["education"].eq(0).sum() == 345


def test_marriage_unknown_category(processed_data):
    assert processed_data["marriage"].eq(0).sum() == 54


def test_financial_data_preservation(raw_data, processed_data):
    financial_columns = [
        "LIMIT_BAL",
        *REPAYMENT_COLUMNS,
        *[f"BILL_AMT{i}" for i in range(1, 7)],
        *PAYMENT_COLUMNS,
    ]

    for column in financial_columns:
        pd.testing.assert_series_equal(
            raw_data[column],
            processed_data[COLUMN_MAPPING[column]],
            check_names=False,
        )


def test_preprocessing_reproducibility(raw_data, processed_data):
    regenerated = prepare_dataset(raw_data)

    pd.testing.assert_frame_equal(
        regenerated,
        processed_data,
    )


# --------------------------------------------------
# Metadata verification
# --------------------------------------------------


def test_metadata_record_counts(metadata, processed_data):
    statistics = metadata["dataset_statistics"]

    assert statistics["processed_records"] == len(processed_data)
    assert statistics["columns"] == processed_data.shape[1]
    assert statistics["records_removed"] == 0


def test_metadata_default_rate(metadata, processed_data):
    expected = processed_data["default_next_month"].mean()

    assert metadata["dataset_statistics"]["default_rate"] == (
        pytest.approx(expected)
    )


def test_metadata_raw_checksum(metadata):
    checksum = hashlib.sha256(
        RAW_PATH.read_bytes()
    ).hexdigest()

    assert metadata["files"]["raw"]["sha256"] == checksum


def test_metadata_processed_checksum(metadata):
    checksum = hashlib.sha256(
        PROCESSED_PATH.read_bytes()
    ).hexdigest()

    assert metadata["files"]["processed"]["sha256"] == checksum


def test_metadata_quality_audit(metadata, raw_data):
    assert metadata["raw_data_quality_audit"] == (
        audit_dataset(raw_data)
    )


# --------------------------------------------------
# Negative testing: invalid data must be rejected
# --------------------------------------------------


def test_reject_missing_column(raw_data):
    invalid = raw_data.drop(columns="AGE")

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_reject_missing_value(raw_data):
    invalid = raw_data.copy()
    invalid.loc[0, "AGE"] = None

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_reject_duplicate_customer_id(raw_data):
    invalid = raw_data.copy()
    invalid.loc[1, "ID"] = invalid.loc[0, "ID"]

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_reject_invalid_target(raw_data):
    invalid = raw_data.copy()
    invalid.loc[0, "default payment next month"] = 2

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_reject_negative_credit_limit(raw_data):
    invalid = raw_data.copy()
    invalid.loc[0, "LIMIT_BAL"] = -100

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_reject_invalid_repayment_code(raw_data):
    invalid = raw_data.copy()
    invalid.loc[0, "PAY_0"] = 99

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_reject_negative_payment(raw_data):
    invalid = raw_data.copy()
    invalid.loc[0, "PAY_AMT1"] = -100

    with pytest.raises(ValueError):
        validate_dataset(invalid)



# --------------------------------------------------
# End-to-end workflow testing
# --------------------------------------------------


def test_validation_workflow(capsys):
    from src.validate_data import main

    main()

    output = capsys.readouterr().out

    assert "Critical checks passed: 16/16" in output
    assert "Dataset validation: PASSED" in output


def test_preprocessing_workflow(
    tmp_path,
    monkeypatch,
    processed_data,
    capsys,
):
    from src import prepare_data

    temporary_output = tmp_path / "credit_card_default.csv"

    monkeypatch.setattr(
        prepare_data,
        "PROCESSED_DATA_PATH",
        temporary_output,
    )

    prepare_data.main()

    assert temporary_output.is_file()

    regenerated = pd.read_csv(temporary_output)

    pd.testing.assert_frame_equal(
        regenerated,
        processed_data,
    )

    output = capsys.readouterr().out

    assert "CSV round-trip verification: PASSED" in output
    assert "Preprocessing: PASSED" in output


def test_metadata_generation_workflow(
    tmp_path,
    monkeypatch,
    metadata,
):
    from src import generate_metadata

    temporary_output = tmp_path / "dataset_metadata.json"

    monkeypatch.setattr(
        generate_metadata,
        "OUTPUT_PATH",
        temporary_output,
    )

    generate_metadata.main()

    assert temporary_output.is_file()

    regenerated = json.loads(
        temporary_output.read_text(encoding="utf-8")
    )

    assert regenerated == metadata
