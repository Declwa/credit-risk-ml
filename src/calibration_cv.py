
"""Frozen nested group-aware folds for probability calibration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    RANDOM_STATE,
    N_CV_SPLITS,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
    verify_cv_integrity,
)

from src.partition_integrity import (
    verify_partition_integrity,
)

from src.consolidate_predictions import (
    calculate_sha256,
)

from src.visualise_optimised_models import (
    verify_comparison_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

DATA_DIR = PROJECT_ROOT / "data/processed"

INNER_SPLITS = 4

MAX_PREVALENCE_DEVIATION = 0.02

MANIFEST_PATH = (
    DATA_DIR / "calibration_fold_manifest.csv"
)

SUMMARY_PATH = (
    TABLE_DIR / "calibration_fold_summary.csv"
)

LOCK_PATH = (
    TABLE_DIR / "calibration_cv_lock.json"
)


# --------------------------------------------------
# Nested calibration fold generation
# --------------------------------------------------


def generate_nested_folds(
    X,
    y,
    groups,
    outer_folds,
):
    """Create inner folds within each outer training partition.

    All returned indices refer to the original development
    dataset rather than the local outer training subset.
    """

    if len(outer_folds) != N_CV_SPLITS:
        raise ValueError("Incorrect outer fold count.")

    nested = {}

    for outer_number, (
        outer_train,
        outer_validation,
    ) in enumerate(outer_folds, start=1):

        outer_train = np.asarray(
            outer_train,
            dtype=int,
        )

        splitter = StratifiedGroupKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + outer_number,
        )

        local_folds = splitter.split(
            X.iloc[outer_train],
            y.iloc[outer_train],
            groups.iloc[outer_train],
        )

        nested[outer_number] = [
            (
                outer_train[inner_train],
                outer_train[inner_validation],
            )
            for inner_train, inner_validation
            in local_folds
        ]

    return nested


# --------------------------------------------------
# Nested fold validation
# --------------------------------------------------


def validate_nested_folds(
    nested,
    outer_folds,
    y,
    groups,
):
    """Validate group separation and complete inner coverage."""

    if set(nested) != set(
        range(1, N_CV_SPLITS + 1)
    ):
        raise ValueError("Incorrect nested fold identifiers.")

    records = []

    y_array = np.asarray(y)

    group_array = np.asarray(groups)

    for outer_number, (
        outer_train,
        outer_validation,
    ) in enumerate(outer_folds, start=1):

        outer_train = np.asarray(
            outer_train,
            dtype=int,
        )

        outer_validation = np.asarray(
            outer_validation,
            dtype=int,
        )

        outer_train_set = set(outer_train)

        outer_validation_set = set(outer_validation)

        outer_validation_groups = set(
            group_array[outer_validation]
        )

        if outer_train_set & outer_validation_set:
            raise ValueError("Outer index overlap.")

        if set(group_array[outer_train]) & (
            outer_validation_groups
        ):
            raise ValueError("Outer group overlap.")

        inner_folds = nested[outer_number]

        if len(inner_folds) != INNER_SPLITS:
            raise ValueError("Incorrect inner fold count.")

        coverage = np.zeros(
            len(y),
            dtype=int,
        )

        outer_prevalence = float(
            y_array[outer_train].mean()
        )

        for inner_number, (
            inner_train,
            inner_validation,
        ) in enumerate(inner_folds, start=1):

            train_set = set(inner_train)

            validation_set = set(inner_validation)

            if len(train_set) != len(inner_train):
                raise ValueError(
                    "Duplicate inner training indices."
                )

            if len(validation_set) != len(
                inner_validation
            ):
                raise ValueError(
                    "Duplicate inner validation indices."
                )

            if train_set & validation_set:
                raise ValueError("Inner index overlap.")

            if train_set | validation_set != outer_train_set:
                raise ValueError(
                    "Inner folds do not partition "
                    "the outer training dataset."
                )

            if (
                train_set | validation_set
            ) & outer_validation_set:
                raise ValueError(
                    "Outer validation observations "
                    "entered inner calibration folds."
                )

            train_groups = set(
                group_array[inner_train]
            )

            validation_groups = set(
                group_array[inner_validation]
            )

            group_overlap = (
                train_groups & validation_groups
            )

            if group_overlap:
                raise ValueError(
                    "Inner financial profile leakage."
                )

            if (
                train_groups | validation_groups
            ) & outer_validation_groups:
                raise ValueError(
                    "Outer validation group leakage."
                )

            if set(y_array[inner_train]) != {0, 1}:
                raise ValueError(
                    "Inner training fold lacks both classes."
                )

            if set(y_array[inner_validation]) != {0, 1}:
                raise ValueError(
                    "Inner validation fold lacks both classes."
                )

            training_rate = float(
                y_array[inner_train].mean()
            )

            validation_rate = float(
                y_array[inner_validation].mean()
            )

            deviation = abs(
                validation_rate - outer_prevalence
            )

            if deviation > MAX_PREVALENCE_DEVIATION:
                raise ValueError(
                    "Excessive inner prevalence deviation."
                )

            coverage[inner_validation] += 1

            records.append({
                "outer_fold": outer_number,
                "inner_fold": inner_number,
                "outer_training_records": len(outer_train),
                "outer_validation_records": len(
                    outer_validation
                ),
                "inner_training_records": len(inner_train),
                "inner_validation_records": len(
                    inner_validation
                ),
                "inner_training_defaults": int(
                    y_array[inner_train].sum()
                ),
                "inner_validation_defaults": int(
                    y_array[inner_validation].sum()
                ),
                "outer_training_default_rate": (
                    outer_prevalence
                ),
                "inner_training_default_rate": (
                    training_rate
                ),
                "inner_validation_default_rate": (
                    validation_rate
                ),
                "absolute_prevalence_deviation": (
                    deviation
                ),
                "inner_training_unique_profiles": len(
                    train_groups
                ),
                "inner_validation_unique_profiles": len(
                    validation_groups
                ),
                "inner_group_overlap": len(group_overlap),
                "outer_validation_group_overlap": 0,
            })

        if not np.all(
            coverage[outer_train] == 1
        ):
            raise ValueError(
                "Incomplete inner validation coverage."
            )

        if not np.all(
            coverage[outer_validation] == 0
        ):
            raise ValueError(
                "Outer validation contamination."
            )

    summary = pd.DataFrame(records)

    if len(summary) != N_CV_SPLITS * INNER_SPLITS:
        raise ValueError("Incomplete nested fold summary.")

    return summary


# --------------------------------------------------
# Customer-level calibration manifest
# --------------------------------------------------


def create_calibration_manifest(
    nested,
    audit,
    y,
):
    """Record inner validation assignment by customer and outer fold."""

    frames = []

    for outer_number, inner_folds in nested.items():

        for inner_number, (
            _,
            inner_validation,
        ) in enumerate(inner_folds, start=1):

            subset = audit.iloc[
                inner_validation
            ][
                [ID_COLUMN, "profile_group"]
            ].copy()

            subset["outer_fold"] = outer_number

            subset["inner_validation_fold"] = (
                inner_number
            )

            subset[TARGET] = (
                y.iloc[inner_validation].to_numpy()
            )

            frames.append(subset)

    manifest = pd.concat(
        frames,
        ignore_index=True,
    )

    manifest = manifest.sort_values(
        ["outer_fold", ID_COLUMN]
    ).reset_index(drop=True)

    expected_records = (
        len(audit) * (N_CV_SPLITS - 1)
    )

    if len(manifest) != expected_records:
        raise ValueError(
            "Incorrect calibration manifest size."
        )

    if manifest.duplicated(
        ["outer_fold", ID_COLUMN]
    ).any():
        raise ValueError(
            "Duplicate outer fold/customer assignments."
        )

    if manifest.isna().any().any():
        raise ValueError(
            "Missing calibration manifest values."
        )

    if not manifest.groupby(
        ID_COLUMN
    ).size().eq(N_CV_SPLITS - 1).all():

        raise ValueError(
            "Incorrect customer coverage."
        )

    if not manifest.groupby(
        ["outer_fold", "profile_group"]
    )["inner_validation_fold"].nunique().eq(1).all():

        raise ValueError(
            "Financial profile assigned to "
            "multiple inner folds."
        )

    return manifest


# --------------------------------------------------
# Reconstruct frozen inner folds
# --------------------------------------------------


def reconstruct_nested_folds(
    manifest,
    audit,
    y,
    outer_folds,
):
    """Reconstruct global development indices from the manifest."""

    if manifest.duplicated(
        ["outer_fold", ID_COLUMN]
    ).any():

        raise ValueError(
            "Duplicate manifest assignments."
        )

    if set(manifest["outer_fold"]) != set(
        range(1, N_CV_SPLITS + 1)
    ):
        raise ValueError(
            "Invalid manifest outer folds."
        )

    if not manifest[
        "inner_validation_fold"
    ].isin(
        range(1, INNER_SPLITS + 1)
    ).all():

        raise ValueError(
            "Invalid manifest inner fold assignments."
        )

    customer_positions = pd.Series(
        np.arange(len(audit)),
        index=audit[ID_COLUMN].to_numpy(),
    )

    nested = {}

    for outer_number, (
        outer_train,
        _,
    ) in enumerate(outer_folds, start=1):

        subset = manifest.loc[
            manifest["outer_fold"].eq(outer_number)
        ].copy()

        positions = subset[ID_COLUMN].map(
            customer_positions
        )

        if positions.isna().any():
            raise ValueError(
                "Unknown customer in calibration manifest."
            )

        positions = positions.to_numpy(dtype=int)

        if set(positions) != set(outer_train):
            raise ValueError(
                "Manifest outer training coverage differs."
            )

        np.testing.assert_array_equal(
            subset["profile_group"].to_numpy(),
            audit.iloc[positions][
                "profile_group"
            ].to_numpy(),
        )

        np.testing.assert_array_equal(
            subset[TARGET].to_numpy(),
            y.iloc[positions].to_numpy(),
        )

        assignments = subset[
            "inner_validation_fold"
        ].to_numpy()

        nested[outer_number] = []

        for inner_number in range(
            1, INNER_SPLITS + 1
        ):

            inner_train = np.sort(
                positions[assignments != inner_number]
            )

            inner_validation = np.sort(
                positions[assignments == inner_number]
            )

            nested[outer_number].append((
                inner_train,
                inner_validation,
            ))

    return nested


# --------------------------------------------------
# Reproducibility metadata
# --------------------------------------------------


def create_calibration_metadata():
    """Record frozen calibration design and dependencies."""

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"profile_group": "uint64"},
    )

    return {
        "dataset": "development",
        "method": "nested_stratified_group_cross_fitting",
        "development_customers": int(
            manifest[ID_COLUMN].nunique()
        ),
        "outer_folds": N_CV_SPLITS,
        "inner_folds_per_outer_fold": INNER_SPLITS,
        "inner_fold_records": (
            N_CV_SPLITS * INNER_SPLITS
        ),
        "manifest_records": len(manifest),
        "base_random_state": RANDOM_STATE,
        "inner_random_states": [
            RANDOM_STATE + number
            for number in range(
                1, N_CV_SPLITS + 1
            )
        ],
        "maximum_prevalence_deviation": (
            MAX_PREVALENCE_DEVIATION
        ),
        "manifest_sha256": calculate_sha256(
            MANIFEST_PATH
        ),
        "summary_sha256": calculate_sha256(
            SUMMARY_PATH
        ),
        "partition_lock_sha256": calculate_sha256(
            TABLE_DIR / "partition_lock.json"
        ),
        "cv_lock_sha256": calculate_sha256(
            TABLE_DIR / "cv_lock.json"
        ),
        "candidate_manifest_sha256": calculate_sha256(
            TABLE_DIR
            / "provisional_candidate_manifest.json"
        ),
        "comparison_metadata_sha256": calculate_sha256(
            TABLE_DIR
            / "optimised_model_comparison_metadata.json"
        ),
        "protected_test_records_used_for_modelling": 0,
    }


def verify_calibration_integrity():
    """Verify nested fold files against the frozen lock."""

    verify_partition_integrity()

    verify_cv_integrity()

    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            "Calibration cross-validation lock is missing."
        )

    stored = json.loads(
        LOCK_PATH.read_text(encoding="utf-8")
    )

    current = create_calibration_metadata()

    if stored != current:
        raise ValueError(
            "Calibration cross-validation integrity failure."
        )

    return stored


def load_frozen_nested_folds(
    X,
    y,
    groups,
    audit,
    outer_folds,
):
    """Load and validate frozen inner calibration folds."""

    verify_calibration_integrity()

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"profile_group": "uint64"},
    )

    nested = reconstruct_nested_folds(
        manifest,
        audit,
        y,
        outer_folds,
    )

    regenerated_summary = validate_nested_folds(
        nested,
        outer_folds,
        y,
        groups,
    )

    stored_summary = pd.read_csv(
        SUMMARY_PATH
    )

    pd.testing.assert_frame_equal(
        regenerated_summary,
        stored_summary,
        check_dtype=False,
        rtol=1e-9,
        atol=1e-12,
    )

    return nested


# --------------------------------------------------
# Freeze calibration cross-validation
# --------------------------------------------------


def freeze_calibration_folds(
    X,
    y,
    groups,
    audit,
    outer_folds,
):

    if LOCK_PATH.exists():

        print(
            "Existing calibration CV lock detected."
        )

        return load_frozen_nested_folds(
            X,
            y,
            groups,
            audit,
            outer_folds,
        )

    nested = generate_nested_folds(
        X,
        y,
        groups,
        outer_folds,
    )

    summary = validate_nested_folds(
        nested,
        outer_folds,
        y,
        groups,
    )

    manifest = create_calibration_manifest(
        nested,
        audit,
        y,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        MANIFEST_PATH,
        index=False,
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    metadata = create_calibration_metadata()

    with LOCK_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            allow_nan=False,
        )

        file.write("\n")

    return load_frozen_nested_folds(
        X,
        y,
        groups,
        audit,
        outer_folds,
    )


# --------------------------------------------------
# Main calibration design verification
# --------------------------------------------------


def main():

    print("\n=== NESTED CALIBRATION CROSS-VALIDATION ===")

    verify_comparison_integrity()

    X, y, groups, audit = load_modelling_data()

    outer_folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    nested = freeze_calibration_folds(
        X,
        y,
        groups,
        audit,
        outer_folds,
    )

    regenerated = generate_nested_folds(
        X,
        y,
        groups,
        outer_folds,
    )

    for outer_number in nested:

        for frozen_pair, regenerated_pair in zip(
            nested[outer_number],
            regenerated[outer_number],
        ):

            for frozen_indices, regenerated_indices in zip(
                frozen_pair,
                regenerated_pair,
            ):

                np.testing.assert_array_equal(
                    np.sort(frozen_indices),
                    np.sort(regenerated_indices),
                )

    summary = validate_nested_folds(
        nested,
        outer_folds,
        y,
        groups,
    )

    metadata = verify_calibration_integrity()

    print(f"Development customers: {len(X):,}")
    print(f"Development defaults: {int(y.sum()):,}")
    print(f"Outer validation folds: {len(outer_folds)}")
    print(f"Inner folds per outer fold: {INNER_SPLITS}")
    print(f"Inner random states: {metadata['inner_random_states']}")

    print("\n=== NESTED FOLD DISTRIBUTIONS ===")

    print(
        summary[
            [
                "outer_fold",
                "inner_fold",
                "inner_training_records",
                "inner_validation_records",
                "inner_training_defaults",
                "inner_validation_defaults",
                "inner_validation_default_rate",
                "inner_group_overlap",
                "outer_validation_group_overlap",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== INNER VALIDATION COVERAGE ===")

    coverage = summary.groupby(
        "outer_fold",
        as_index=False,
    ).agg(
        outer_training_records=(
            "outer_training_records",
            "first",
        ),
        inner_validation_records=(
            "inner_validation_records",
            "sum",
        ),
        inner_validation_defaults=(
            "inner_validation_defaults",
            "sum",
        ),
    )

    coverage["coverage_percent"] = (
        100
        * coverage["inner_validation_records"]
        / coverage["outer_training_records"]
    )

    print(
        coverage.round(6).to_string(index=False)
    )

    print("\n=== PREVALENCE STABILITY ===")

    print(
        "Maximum inner validation prevalence deviation: "
        f"{100 * summary['absolute_prevalence_deviation'].max():.6f} "
        "percentage points"
    )

    print("\n=== FROZEN CALIBRATION FILES ===")

    for path in [
        MANIFEST_PATH,
        SUMMARY_PATH,
        LOCK_PATH,
    ]:

        print(path.relative_to(PROJECT_ROOT))

    print("\n=== CALIBRATION CROSS-VALIDATION SUMMARY ===")

    print("Partition integrity: PASSED")
    print("Outer cross-validation integrity: PASSED")
    print("Model shortlist integrity: PASSED")
    print(f"Outer folds: {N_CV_SPLITS}")
    print(f"Inner folds per outer fold: {INNER_SPLITS}")
    print(f"Total nested fold records: {len(summary)}")

    print(
        f"Calibration manifest records: "
        f"{metadata['manifest_records']:,}"
    )

    print("Inner validation coverage: 100%")
    print("Inner financial profile overlap: 0")
    print("Outer validation contamination: 0")
    print("Fold reproducibility: PASSED")
    print("Calibration folds: FROZEN")
    print("New models trained: 0")
    print("Calibrators fitted: 0")
    print("Protected test records used for modelling: 0")
    print("Nested calibration cross-validation: PASSED")


if __name__ == "__main__":
    main()
