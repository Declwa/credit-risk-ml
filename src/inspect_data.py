
"""Inspect the original UCI credit card default dataset."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "credit_card_default.xls"
)


def inspect_dataset() -> None:
    """Inspect dataset structure and basic data quality."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_excel(
        DATA_PATH,
        header=1,
        engine="calamine",
    )

    print("\n=== DATASET DIMENSIONS ===")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    print("\n=== COLUMN NAMES ===")
    for index, column in enumerate(df.columns, start=1):
        print(f"{index:02d}. {column}")

    print("\n=== FIRST FIVE RECORDS ===")
    print(df.head().to_string(index=False))

    print("\n=== DATA TYPES ===")
    print(df.dtypes.to_string())

    print("\n=== MISSING VALUES ===")
    print(f"Total missing values: {df.isna().sum().sum():,}")

    print("\n=== DUPLICATE RECORDS ===")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    print("\n=== CUSTOMER ID VALIDATION ===")
    print(f"Unique IDs: {df['ID'].nunique():,}")
    print(f"Duplicate IDs: {df['ID'].duplicated().sum():,}")

    target = "default payment next month"

    print("\n=== TARGET DISTRIBUTION ===")

    distribution = pd.DataFrame({
        "Count": df[target].value_counts().sort_index(),
        "Percentage": (
            df[target]
            .value_counts(normalize=True)
            .sort_index()
            .mul(100)
            .round(2)
        ),
    })

    print(distribution.to_string())

    print("\n=== DESCRIPTIVE STATISTICS ===")
    print(df.describe().round(2).T.to_string())

    print("\n=== CATEGORICAL VARIABLE VALUES ===")

    for column in ["SEX", "EDUCATION", "MARRIAGE"]:
        print(f"\n{column}:")
        print(df[column].value_counts().sort_index().to_string())

    print("\n=== REPAYMENT STATUS VALUES ===")

    for column in [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6",
    ]:
        print(f"{column}: {sorted(df[column].unique().tolist())}")

    print("\n=== INSPECTION COMPLETE ===")


if __name__ == "__main__":
    inspect_dataset()
