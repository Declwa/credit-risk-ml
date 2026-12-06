
"""Validate the structure and quality of the raw credit risk dataset."""

import logging
from pathlib import Path

import pandas as pd
from pandas.api.types import is_integer_dtype


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/raw/credit_card_default.xls"

TARGET_COLUMN = "default payment next month"

REPAYMENT_COLUMNS = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6",
]

BILL_COLUMNS = [
    f"BILL_AMT{i}" for i in range(1, 7)
]

PAYMENT_COLUMNS = [
    f"PAY_AMT{i}" for i in range(1, 7)
]

EXPECTED_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *REPAYMENT_COLUMNS,
    *BILL_COLUMNS,
    *PAYMENT_COLUMNS,
    TARGET_COLUMN,
]

EXPECTED_ROWS = 30_000

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def validate_dataset(df: pd.DataFrame) -> None:
    """Raise an exception if a critical validation rule fails."""

    checks = {
        "Expected column names and order":
            list(df.columns) == EXPECTED_COLUMNS,

        "Expected number of records":
            len(df) == EXPECTED_ROWS,

        "No missing values":
            not df.isna().any().any(),

        "Integer column data types":
            all(is_integer_dtype(dtype) for dtype in df.dtypes),
    }

    for name, passed in checks.items():
        if not passed:
            raise ValueError(f"FAILED: {name}")

        logger.info("PASS: %s", name)

    checks = {
        "Unique customer identifiers":
            df["ID"].is_unique,

        "Positive customer identifiers":
            df["ID"].gt(0).all(),

        "No duplicate rows":
            not df.duplicated().any(),

        "Positive credit limits":
            df["LIMIT_BAL"].gt(0).all(),

        "Plausible customer ages":
            df["AGE"].between(18, 120).all(),

        "Valid sex codes":
            df["SEX"].isin([1, 2]).all(),

        "Recognised education codes":
            df["EDUCATION"].isin(range(7)).all(),

        "Recognised marriage codes":
            df["MARRIAGE"].isin(range(4)).all(),

        "Valid repayment status range":
            df[REPAYMENT_COLUMNS].isin(range(-2, 10)).all().all(),

        "Non-negative payment amounts":
            df[PAYMENT_COLUMNS].ge(0).all().all(),

        "Binary target with both classes":
            set(df[TARGET_COLUMN].unique()) == {0, 1},

        "Expected source target distribution":
            df[TARGET_COLUMN].value_counts().to_dict()
            == {0: 23364, 1: 6636},
    }

    for name, passed in checks.items():
        if not passed:
            raise ValueError(f"FAILED: {name}")

        logger.info("PASS: %s", name)

    logger.info("All 16 critical validation checks passed")


def audit_dataset(df: pd.DataFrame) -> dict[str, int]:
    """Quantify non-critical data quality observations."""

    audit = {
        "Undocumented education codes":
            int(df["EDUCATION"].isin([0, 5, 6]).sum()),

        "Undocumented marriage codes":
            int(df["MARRIAGE"].eq(0).sum()),

        "Customers with negative bill amounts":
            int(df[BILL_COLUMNS].lt(0).any(axis=1).sum()),

        "Negative bill amount observations":
            int(df[BILL_COLUMNS].lt(0).sum().sum()),

        "Customers with repayment code -2":
            int(df[REPAYMENT_COLUMNS].eq(-2).any(axis=1).sum()),

        "Customers with repayment code 0":
            int(df[REPAYMENT_COLUMNS].eq(0).any(axis=1).sum()),

        "Customers with bills exceeding credit limit":
            int(
                df[BILL_COLUMNS]
                .gt(df["LIMIT_BAL"], axis=0)
                .any(axis=1)
                .sum()
            ),

        "Duplicate records excluding customer ID":
            int(df.drop(columns="ID").duplicated().sum()),
    }

    return audit


def main() -> None:
    """Load, validate and audit the original dataset."""

    df = pd.read_excel(
        DATA_PATH,
        header=1,
        engine="calamine",
    )

    print("\n=== CRITICAL VALIDATION CHECKS ===", flush=True)
    validate_dataset(df)

    print("\n=== DATA QUALITY AUDIT ===")

    audit = audit_dataset(df)

    for name, count in audit.items():
        print(f"{name}: {count:,}")

    print("\n=== VALIDATION SUMMARY ===")
    print("Critical checks passed: 16/16")
    print(f"Records retained: {len(df):,}")
    print("Records removed: 0")
    print("Dataset validation: PASSED")


if __name__ == "__main__":
    main()
