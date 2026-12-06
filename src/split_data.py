
"""Create leakage-aware development and protected test datasets."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data/processed"

SOURCE_PATH = DATA_DIR / "credit_card_default.csv"

DEVELOPMENT_PATH = DATA_DIR / "development.csv"
TEST_PATH = DATA_DIR / "test.csv"
MANIFEST_PATH = DATA_DIR / "split_manifest.csv"

SUMMARY_PATH = (
    PROJECT_ROOT / "outputs/tables/split_summary.json"
)

RANDOM_STATE = 42
N_SPLITS = 5

TARGET = "default_next_month"
ID_COLUMN = "customer_id"

DEMOGRAPHIC_COLUMNS = [
    "sex",
    "education",
    "marriage",
    "age",
]

EXCLUDED_COLUMNS = [
    ID_COLUMN,
    TARGET,
    *DEMOGRAPHIC_COLUMNS,
]


def get_predictor_columns(df: pd.DataFrame) -> list[str]:
    """Identify the primary financial predictors."""

    predictors = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    if len(predictors) != 19:
        raise ValueError("Expected 19 primary predictors.")

    return predictors


def create_profile_groups(
    df: pd.DataFrame,
    predictors: list[str],
) -> pd.Series:
    """Assign identical financial profiles to the same group."""

    return pd.util.hash_pandas_object(
        df[predictors],
        index=False,
    )


def partition_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a reproducible group-aware data partition."""

    predictors = get_predictor_columns(df)

    groups = create_profile_groups(df, predictors)

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    development_idx, test_idx = next(
        splitter.split(
            df[predictors],
            df[TARGET],
            groups=groups,
        )
    )

    development = df.iloc[development_idx].copy()
    test = df.iloc[test_idx].copy()

    development_groups = set(groups.iloc[development_idx])
    test_groups = set(groups.iloc[test_idx])

    if development_groups.intersection(test_groups):
        raise ValueError("Financial profile leakage detected.")

    if set(development[ID_COLUMN]).intersection(test[ID_COLUMN]):
        raise ValueError("Customer identifier leakage detected.")

    if len(development) + len(test) != len(df):
        raise ValueError("Dataset records were lost during splitting.")

    for partition in [development, test]:
        if set(partition[TARGET].unique()) != {0, 1}:
            raise ValueError("A partition does not contain both classes.")

    test_fraction = len(test) / len(df)

    if abs(test_fraction - 0.20) > 0.02:
        raise ValueError("Unexpected test partition size.")

    for partition in [development, test]:
        prevalence_difference = abs(
            partition[TARGET].mean() - df[TARGET].mean()
        )

        if prevalence_difference > 0.02:
            raise ValueError("Excessive class prevalence imbalance.")

    manifest = pd.concat(
        [
            pd.DataFrame({
                ID_COLUMN: development[ID_COLUMN].to_numpy(),
                "profile_group": groups.iloc[
                    development_idx
                ].to_numpy(),
                "partition": "development",
            }),
            pd.DataFrame({
                ID_COLUMN: test[ID_COLUMN].to_numpy(),
                "profile_group": groups.iloc[
                    test_idx
                ].to_numpy(),
                "partition": "test",
            }),
        ],
        ignore_index=True,
    )

    return development, test, manifest


def main() -> None:
    """Create, verify and export the dataset partitions."""

    df = pd.read_csv(SOURCE_PATH)

    if df.shape != (30_000, 25):
        raise ValueError("Unexpected source dataset dimensions.")

    if not df[ID_COLUMN].is_unique:
        raise ValueError("Customer identifiers must be unique.")

    if df.isna().any().any():
        raise ValueError("Unexpected missing values.")

    predictors = get_predictor_columns(df)
    groups = create_profile_groups(df, predictors)

    profile_sizes = groups.value_counts()

    repeated_profiles = int(profile_sizes.gt(1).sum())

    customers_in_repeated_profiles = int(
        profile_sizes[profile_sizes.gt(1)].sum()
    )

    conflicting_targets = int(
        df.groupby(groups)[TARGET].nunique().gt(1).sum()
    )

    development, test, manifest = partition_dataset(df)

    development.to_csv(DEVELOPMENT_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    manifest.to_csv(MANIFEST_PATH, index=False)

    summary = {
        "method": "StratifiedGroupKFold",
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "source_sha256": hashlib.sha256(
            SOURCE_PATH.read_bytes()
        ).hexdigest(),
        "primary_predictors": predictors,
        "excluded_columns": EXCLUDED_COLUMNS,
        "total_records": len(df),
        "unique_financial_profiles": int(groups.nunique()),
        "repeated_financial_profiles": repeated_profiles,
        "customers_in_repeated_profiles": (
            customers_in_repeated_profiles
        ),
        "profiles_with_conflicting_targets": conflicting_targets,
        "development_records": len(development),
        "test_records": len(test),
        "development_percentage": round(
            len(development) / len(df) * 100, 2
        ),
        "test_percentage": round(
            len(test) / len(df) * 100, 2
        ),
        "overall_default_rate_percent": round(
            df[TARGET].mean() * 100, 4
        ),
        "development_default_rate_percent": round(
            development[TARGET].mean() * 100, 4
        ),
        "test_default_rate_percent": round(
            test[TARGET].mean() * 100, 4
        ),
        "customer_id_overlap": 0,
        "financial_profile_overlap": 0,
        "records_removed": 0,
    }

    SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=4) + "\n",
        encoding="utf-8",
    )

    print("\n=== FINANCIAL PROFILE AUDIT ===")
    print(f"Primary predictors: {len(predictors)}")
    print(f"Unique financial profiles: {groups.nunique():,}")
    print(f"Repeated financial profiles: {repeated_profiles:,}")
    print(
        "Customers in repeated profiles: "
        f"{customers_in_repeated_profiles:,}"
    )
    print(
        "Profiles with conflicting targets: "
        f"{conflicting_targets:,}"
    )

    print("\n=== DATASET PARTITION SUMMARY ===")

    for name, partition in [
        ("Development", development),
        ("Test", test),
    ]:
        print(f"\n{name} dataset:")
        print(f"Records: {len(partition):,}")
        print(f"Percentage: {len(partition) / len(df):.2%}")
        print(f"Default rate: {partition[TARGET].mean():.2%}")

    print("\n=== LEAKAGE PREVENTION CHECKS ===")
    print("Customer ID overlap: 0")
    print("Financial profile overlap: 0")
    print("Records removed: 0")
    print("Class distribution checks: PASSED")

    print("\n=== EXPORTED FILES ===")

    for path in [
        DEVELOPMENT_PATH,
        TEST_PATH,
        MANIFEST_PATH,
        SUMMARY_PATH,
    ]:
        print(path.relative_to(PROJECT_ROOT))

    print("\nDataset partitioning: PASSED")


if __name__ == "__main__":
    main()
