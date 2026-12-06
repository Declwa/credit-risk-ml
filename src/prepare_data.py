
"""Standardise and export the validated credit risk dataset."""

import logging
from pathlib import Path

import pandas as pd

from src.validate_data import validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data/raw/credit_card_default.xls"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data/processed/credit_card_default.csv"
)

COLUMN_MAPPING = {
    "ID": "customer_id",
    "LIMIT_BAL": "credit_limit",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "repayment_status_sep",
    "PAY_2": "repayment_status_aug",
    "PAY_3": "repayment_status_jul",
    "PAY_4": "repayment_status_jun",
    "PAY_5": "repayment_status_may",
    "PAY_6": "repayment_status_apr",
    "default payment next month": "default_next_month",
}

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]

for index, month in enumerate(MONTHS, start=1):
    COLUMN_MAPPING[f"BILL_AMT{index}"] = f"bill_amount_{month}"
    COLUMN_MAPPING[f"PAY_AMT{index}"] = f"payment_amount_{month}"


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise columns and undocumented education codes."""

    validate_dataset(df)

    prepared = df.copy()

    prepared = prepared.rename(columns=COLUMN_MAPPING)

    education_mask = prepared["education"].isin([0, 5, 6])

    logger.info(
        "Education records classified as unknown: %s",
        f"{education_mask.sum():,}",
    )

    prepared.loc[education_mask, "education"] = 0

    logger.info(
        "Marriage records classified as unknown: %s",
        f"{prepared['marriage'].eq(0).sum():,}",
    )

    # Verify that preprocessing preserves dataset integrity.
    if prepared.shape != df.shape:
        raise ValueError("Dataset dimensions changed unexpectedly.")

    if prepared.isna().any().any():
        raise ValueError("Preprocessing introduced missing values.")

    if not prepared["customer_id"].is_unique:
        raise ValueError("Customer identifiers are not unique.")

    if not prepared["education"].isin(range(5)).all():
        raise ValueError("Unexpected education codes remain.")

    if not prepared["default_next_month"].equals(
        df["default payment next month"]
    ):
        raise ValueError("Target values changed during preprocessing.")

    if list(prepared.columns) != [
        COLUMN_MAPPING[column] for column in df.columns
    ]:
        raise ValueError("Unexpected processed column names.")

    logger.info("All preprocessing integrity checks passed")

    return prepared


def main() -> None:
    """Load, prepare and export the analytical dataset."""

    df = pd.read_excel(
        RAW_DATA_PATH,
        header=1,
        engine="calamine",
    )

    prepared = prepare_dataset(df)

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = PROCESSED_DATA_PATH.with_suffix(".tmp")

    prepared.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8",
    )

    # Verify the exported CSV before replacing the output.
    reloaded = pd.read_csv(temporary_path)

    pd.testing.assert_frame_equal(prepared, reloaded)

    temporary_path.replace(PROCESSED_DATA_PATH)

    print("\n=== PREPROCESSING SUMMARY ===")
    print(f"Original records: {len(df):,}")
    print(f"Processed records: {len(prepared):,}")
    print(f"Columns: {prepared.shape[1]}")
    print(f"Records removed: {len(df) - len(prepared):,}")
    print(f"Missing values: {prepared.isna().sum().sum():,}")

    print("\n=== STANDARDISED EDUCATION CODES ===")
    print(prepared["education"].value_counts().sort_index())

    print("\n=== STANDARDISED COLUMN NAMES ===")

    for index, column in enumerate(prepared.columns, start=1):
        print(f"{index:02d}. {column}")

    print("\n=== TARGET DISTRIBUTION ===")
    print(
        prepared["default_next_month"]
        .value_counts()
        .sort_index()
    )

    print("\n=== EXPORT SUMMARY ===")
    print(f"Output: {PROCESSED_DATA_PATH}")
    print(
        f"File size: "
        f"{PROCESSED_DATA_PATH.stat().st_size / 1_000_000:.2f} MB"
    )
    print("CSV round-trip verification: PASSED")
    print("Preprocessing: PASSED")


if __name__ == "__main__":
    main()
