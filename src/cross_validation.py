
"""Reproducible group-aware cross-validation for credit risk models."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from src.feature_config import (
    RAW_FEATURES,
    DEMOGRAPHIC_COLUMNS,
    ID_COLUMN,
    TARGET,
    RANDOM_STATE,
    N_CV_SPLITS,
)

from src.eda_descriptive import load_development_data
from src.split_data import create_profile_groups

from src.partition_integrity import (
    verify_partition_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"

SPLIT_MANIFEST_PATH = DATA_DIR / "split_manifest.csv"

CV_MANIFEST_PATH = DATA_DIR / "cv_fold_manifest.csv"

CV_SUMMARY_PATH = TABLE_DIR / "cv_fold_summary.csv"

CV_LOCK_PATH = TABLE_DIR / "cv_lock.json"


def calculate_sha256(path: Path) -> str:
    """Calculate a file checksum."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_modelling_data() -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.DataFrame,
]:
    """Load aligned development predictors, outcomes and groups."""

    verify_partition_integrity()

    df = load_development_data()

    manifest = pd.read_csv(
        SPLIT_MANIFEST_PATH,
        dtype={"profile_group": "uint64"},
    )

    manifest = manifest.loc[
        manifest["partition"].eq("development"),
        [ID_COLUMN, "profile_group"],
    ]

    aligned = df.merge(
        manifest,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(aligned) != len(df):
        raise ValueError("Development alignment changed row count.")

    if aligned["profile_group"].isna().any():
        raise ValueError("Missing financial profile groups.")

    np.testing.assert_array_equal(
        aligned[ID_COLUMN].to_numpy(),
        df[ID_COLUMN].to_numpy(),
    )

    X = aligned[RAW_FEATURES].copy()

    y = aligned[TARGET].astype(int).copy()

    groups = aligned["profile_group"].astype("uint64").copy()

    expected_groups = create_profile_groups(
        X,
        RAW_FEATURES,
    )

    np.testing.assert_array_equal(
        groups.to_numpy(),
        np.asarray(expected_groups, dtype="uint64"),
    )

    audit = aligned[
        [
            ID_COLUMN,
            *DEMOGRAPHIC_COLUMNS,
            "profile_group",
        ]
    ].copy()

    if not (
        X.index.equals(y.index)
        and X.index.equals(groups.index)
        and X.index.equals(audit.index)
    ):
        raise ValueError("Modelling inputs are misaligned.")

    return X, y, groups, audit


def generate_cv_folds(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic stratified group folds."""

    splitter = StratifiedGroupKFold(
        n_splits=N_CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    return list(
        splitter.split(
            X,
            y,
            groups=groups,
        )
    )


def validate_cv_folds(
    folds: list[tuple[np.ndarray, np.ndarray]],
    y: pd.Series,
    groups: pd.Series,
) -> pd.DataFrame:
    """Validate fold coverage, class balance and group isolation."""

    n_records = len(y)

    if len(folds) != N_CV_SPLITS:
        raise ValueError("Unexpected number of CV folds.")

    validation_counts = np.zeros(
        n_records,
        dtype=int,
    )

    overall_rate = y.mean()

    records = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError(
                f"Observation overlap in fold {fold_number}."
            )

        if (
            len(train_idx) != len(np.unique(train_idx))
            or len(val_idx) != len(np.unique(val_idx))
        ):
            raise ValueError("Duplicate fold indices.")

        combined = np.sort(
            np.concatenate([train_idx, val_idx])
        )

        np.testing.assert_array_equal(
            combined,
            np.arange(n_records),
        )

        train_groups = set(
            groups.iloc[train_idx]
        )

        val_groups = set(
            groups.iloc[val_idx]
        )

        group_overlap = len(
            train_groups.intersection(val_groups)
        )

        if group_overlap:
            raise ValueError(
                f"Financial profile leakage in fold {fold_number}."
            )

        validation_counts[val_idx] += 1

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        if y_train.nunique() != 2 or y_val.nunique() != 2:
            raise ValueError(
                f"Missing target class in fold {fold_number}."
            )

        train_rate = y_train.mean()
        val_rate = y_val.mean()

        if abs(val_rate - overall_rate) > 0.02:
            raise ValueError(
                f"Excessive class imbalance in fold {fold_number}."
            )

        records.append({
            "fold": fold_number,
            "training_records": len(train_idx),
            "validation_records": len(val_idx),
            "training_defaults": int(y_train.sum()),
            "validation_defaults": int(y_val.sum()),
            "training_default_rate_percent": train_rate * 100,
            "validation_default_rate_percent": val_rate * 100,
            "training_unique_profiles": len(train_groups),
            "validation_unique_profiles": len(val_groups),
            "financial_profile_overlap": group_overlap,
        })

    if not np.all(validation_counts == 1):
        raise ValueError(
            "Development records do not appear exactly once "
            "in validation folds."
        )

    return pd.DataFrame(records)


def create_cv_manifest(
    folds: list[tuple[np.ndarray, np.ndarray]],
    audit: pd.DataFrame,
) -> pd.DataFrame:
    """Assign each development customer to one validation fold."""

    assignments = np.full(
        len(audit),
        -1,
        dtype=int,
    )

    for fold_number, (_, val_idx) in enumerate(
        folds,
        start=1,
    ):
        assignments[val_idx] = fold_number

    if (assignments < 1).any():
        raise ValueError("Unassigned development records.")

    manifest = audit[
        [ID_COLUMN, "profile_group"]
    ].copy()

    manifest["validation_fold"] = assignments

    if not manifest[ID_COLUMN].is_unique:
        raise ValueError("Duplicate IDs in CV manifest.")

    if (
        manifest.groupby("profile_group")["validation_fold"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("Profiles assigned to multiple CV folds.")

    return manifest


def create_cv_metadata() -> dict:
    """Generate metadata linking CV assignments to frozen data."""

    return {
        "method": "StratifiedGroupKFold",
        "random_state": RANDOM_STATE,
        "n_splits": N_CV_SPLITS,
        "development_records": 24000,
        "manifest_sha256": calculate_sha256(
            CV_MANIFEST_PATH
        ),
        "split_manifest_sha256": calculate_sha256(
            SPLIT_MANIFEST_PATH
        ),
        "development_sha256": calculate_sha256(
            DATA_DIR / "development.csv"
        ),
    }


def verify_cv_integrity() -> dict:
    """Verify frozen cross-validation assignments."""

    verify_partition_integrity()

    if not CV_LOCK_PATH.is_file():
        raise FileNotFoundError(
            "Cross-validation lock file is missing."
        )

    expected = json.loads(
        CV_LOCK_PATH.read_text(encoding="utf-8")
    )

    actual = create_cv_metadata()

    if actual != expected:
        raise ValueError(
            "Cross-validation integrity check failed."
        )

    return actual


def load_frozen_cv_folds(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    audit: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reconstruct CV index arrays from the frozen manifest."""

    verify_cv_integrity()

    if not (
        X.index.equals(y.index)
        and X.index.equals(groups.index)
        and X.index.equals(audit.index)
    ):
        raise ValueError("Cross-validation inputs are misaligned.")

    manifest = pd.read_csv(
        CV_MANIFEST_PATH,
        dtype={"profile_group": "uint64"},
    )

    if len(manifest) != len(audit):
        raise ValueError("Unexpected CV manifest size.")

    aligned = audit[[ID_COLUMN]].merge(
        manifest,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if aligned["validation_fold"].isna().any():
        raise ValueError("Missing frozen CV assignments.")

    np.testing.assert_array_equal(
        aligned["profile_group"].to_numpy(),
        groups.to_numpy(),
    )

    assignments = aligned["validation_fold"].to_numpy()

    folds = []

    for fold_number in range(1, N_CV_SPLITS + 1):

        train_idx = np.flatnonzero(
            assignments != fold_number
        )

        val_idx = np.flatnonzero(
            assignments == fold_number
        )

        folds.append(
            (train_idx, val_idx)
        )

    validate_cv_folds(folds, y, groups)

    return folds


def freeze_cv_folds(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    audit: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create frozen CV assignments or load existing assignments."""

    if CV_LOCK_PATH.exists():

        print("Existing CV lock detected.")

        return load_frozen_cv_folds(
            X,
            y,
            groups,
            audit,
        )

    folds = generate_cv_folds(
        X,
        y,
        groups,
    )

    validate_cv_folds(
        folds,
        y,
        groups,
    )

    manifest = create_cv_manifest(
        folds,
        audit,
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        CV_MANIFEST_PATH,
        index=False,
    )

    metadata = create_cv_metadata()

    with CV_LOCK_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

        file.write("\n")

    verify_cv_integrity()

    print("Cross-validation assignments frozen.")

    return folds


def main() -> None:
    """Create and verify reproducible development CV folds."""

    X, y, groups, audit = load_modelling_data()

    folds = freeze_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    summary = validate_cv_folds(
        folds,
        y,
        groups,
    )

    summary.round(4).to_csv(
        CV_SUMMARY_PATH,
        index=False,
    )

    regenerated = generate_cv_folds(
        X,
        y,
        groups,
    )

    for original, repeated in zip(
        folds,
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

    print("\n=== CROSS-VALIDATION CONFIGURATION ===")
    print("Method: StratifiedGroupKFold")
    print(f"Development records: {len(X):,}")
    print(f"Financial predictors: {X.shape[1]}")
    print(f"Unique financial profiles: {groups.nunique():,}")
    print(f"Number of folds: {N_CV_SPLITS}")
    print(f"Random state: {RANDOM_STATE}")
    print(f"Overall default rate: {y.mean() * 100:.4f}%")

    print("\n=== FOLD DISTRIBUTION ===")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n=== VALIDATION COVERAGE ===")

    print(
        f"Total validation observations: "
        f"{summary['validation_records'].sum():,}"
    )

    print(
        f"Total validation defaults: "
        f"{summary['validation_defaults'].sum():,}"
    )

    print(
        f"Financial profile overlap: "
        f"{summary['financial_profile_overlap'].sum()}"
    )

    print("\n=== EXPORTED FILES ===")
    print(CV_MANIFEST_PATH.relative_to(PROJECT_ROOT))
    print(CV_SUMMARY_PATH.relative_to(PROJECT_ROOT))
    print(CV_LOCK_PATH.relative_to(PROJECT_ROOT))

    print("\n=== CROSS-VALIDATION SUMMARY ===")
    print("Partition integrity: PASSED")
    print("CV integrity: PASSED")
    print("Fold reproducibility: PASSED")
    print("Validation coverage: 100%")
    print("Financial profile leakage: 0")
    print("Protected test records used for CV: 0")
    print("Models trained: 0")
    print("Cross-validation framework: PASSED")


if __name__ == "__main__":
    main()
