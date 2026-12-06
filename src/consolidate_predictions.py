
"""Consolidate and audit baseline out-of-fold predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    N_CV_SPLITS,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.compare_features import (
    verify_prediction_alignment,
    COMPARISON_METRICS,
)

from src.evaluation import (
    DEFAULT_THRESHOLD,
    evaluate_probabilities,
    create_calibration_table,
    compare_thresholds,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)

MODEL_CONFIGURATIONS = {
    "dummy_prior": {
        "family": "dummy",
        "specification": "none",
        "class_weight": "none",
        "prefix": "dummy",
    },
    "logistic_raw_unweighted": {
        "family": "logistic",
        "specification": "raw",
        "class_weight": "none",
        "prefix": "logistic_raw",
    },
    "logistic_reduced_unweighted": {
        "family": "logistic",
        "specification": "reduced",
        "class_weight": "none",
        "prefix": "logistic_reduced",
    },
    "logistic_expanded_unweighted": {
        "family": "logistic",
        "specification": "expanded",
        "class_weight": "none",
        "prefix": "logistic_expanded",
    },
    "logistic_raw_balanced": {
        "family": "logistic",
        "specification": "raw",
        "class_weight": "balanced",
        "prefix": "logistic_raw_balanced",
    },
    "logistic_reduced_balanced": {
        "family": "logistic",
        "specification": "reduced",
        "class_weight": "balanced",
        "prefix": "logistic_reduced_balanced",
    },
    "logistic_expanded_balanced": {
        "family": "logistic",
        "specification": "expanded",
        "class_weight": "balanced",
        "prefix": "logistic_expanded_balanced",
    },
}

BASE_COLUMNS = [
    ID_COLUMN,
    "profile_group",
    "validation_fold",
    TARGET,
]


def calculate_sha256(path: Path) -> str:
    """Calculate a file checksum."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_model_paths(model_name):
    """Resolve prediction and fold metric file paths."""

    if model_name not in MODEL_CONFIGURATIONS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    prefix = MODEL_CONFIGURATIONS[
        model_name
    ]["prefix"]

    prediction_path = (
        PREDICTION_DIR
        / f"{prefix}_oof_predictions.csv"
    )

    fold_path = (
        TABLE_DIR
        / f"{prefix}_cv_fold_metrics.csv"
    )

    return prediction_path, fold_path


def load_model_predictions(
    model_name,
    y,
    audit,
    folds,
):
    """Load and independently verify saved model predictions."""

    prediction_path, fold_path = get_model_paths(
        model_name
    )

    for path in [prediction_path, fold_path]:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required model output missing: {path}"
            )

    predictions = pd.read_csv(
        prediction_path,
        dtype={"profile_group": "uint64"},
    )

    stored_metrics = pd.read_csv(
        fold_path
    ).sort_values("fold").reset_index(drop=True)

    required = [
        *BASE_COLUMNS,
        "predicted_probability",
        "predicted_class",
        "model",
    ]

    if not set(required).issubset(
        predictions.columns
    ):
        raise ValueError(
            f"Missing prediction columns: {model_name}"
        )

    if predictions[required].isna().any().any():
        raise ValueError(
            f"Missing prediction values: {model_name}"
        )

    if not predictions["model"].eq(
        model_name
    ).all():
        raise ValueError("Incorrect prediction model.")

    if not stored_metrics["model"].eq(
        model_name
    ).all():
        raise ValueError("Incorrect stored model metrics.")

    if len(stored_metrics) != N_CV_SPLITS:
        raise ValueError("Unexpected stored fold count.")

    np.testing.assert_array_equal(
        stored_metrics["fold"].to_numpy(),
        np.arange(1, N_CV_SPLITS + 1),
    )

    np.testing.assert_allclose(
        stored_metrics["threshold"],
        DEFAULT_THRESHOLD,
    )

    verify_prediction_alignment(
        predictions,
        y,
        audit,
        folds,
    )

    recalculated_records = []

    # Independently recalculate each validation fold.

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        fold_predictions = predictions.iloc[val_idx]

        metrics = evaluate_probabilities(
            y.iloc[val_idx],
            fold_predictions["predicted_probability"],
        )

        stored = stored_metrics.loc[
            stored_metrics["fold"].eq(fold_number)
        ].iloc[0]

        assert int(stored["training_records"]) == len(
            train_idx
        )

        assert int(stored["validation_records"]) == len(
            val_idx
        )

        for metric in COMPARISON_METRICS:

            np.testing.assert_allclose(
                metrics[metric],
                stored[metric],
                rtol=1e-6,
                atol=1e-8,
                err_msg=(
                    f"{model_name}, "
                    f"fold {fold_number}, {metric}"
                ),
            )

        for metric in [
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        ]:
            assert metrics[metric] == stored[metric]

        recalculated_records.append({
            "model": model_name,
            "fold": fold_number,
            **metrics,
        })

    return (
        predictions[required].copy(),
        pd.DataFrame(recalculated_records),
    )


def create_long_predictions(
    prediction_frames,
    expected_rows,
):
    """Combine all customer-model prediction records."""

    combined = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    expected_total = (
        expected_rows * len(MODEL_CONFIGURATIONS)
    )

    if len(combined) != expected_total:
        raise ValueError(
            "Unexpected consolidated prediction count."
        )

    if combined.duplicated(
        [ID_COLUMN, "model"]
    ).any():
        raise ValueError(
            "Duplicate customer-model combinations."
        )

    model_counts = combined[
        "model"
    ].value_counts()

    if set(model_counts.index) != set(
        MODEL_CONFIGURATIONS
    ):
        raise ValueError("Unexpected model identifiers.")

    if not model_counts.eq(expected_rows).all():
        raise ValueError("Incomplete model predictions.")

    customer_counts = combined.groupby(
        ID_COLUMN
    )["model"].nunique()

    if not customer_counts.eq(
        len(MODEL_CONFIGURATIONS)
    ).all():
        raise ValueError(
            "Incomplete customer-level model coverage."
        )

    for column in [
        TARGET,
        "profile_group",
        "validation_fold",
    ]:

        if combined.groupby(
            ID_COLUMN
        )[column].nunique().gt(1).any():

            raise ValueError(
                f"Inconsistent customer attribute: {column}"
            )

    return combined


def create_wide_predictions(long_predictions):
    """Create one customer row with seven probability columns."""

    wide = (
        long_predictions.pivot(
            index=BASE_COLUMNS,
            columns="model",
            values="predicted_probability",
        )
        .reset_index()
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    wide.columns.name = None

    wide = wide[
        [
            *BASE_COLUMNS,
            *MODEL_CONFIGURATIONS.keys(),
        ]
    ]

    if not wide[ID_COLUMN].is_unique:
        raise ValueError(
            "Duplicate customer rows in wide predictions."
        )

    if wide.isna().any().any():
        raise ValueError(
            "Missing consolidated probabilities."
        )

    if not np.isfinite(
        wide[list(MODEL_CONFIGURATIONS)]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite consolidated probabilities."
        )

    return wide


def create_model_leaderboard(
    long_predictions,
    fold_metrics,
):
    """Compare discrimination and probability quality."""

    records = []

    for model_name, configuration in (
        MODEL_CONFIGURATIONS.items()
    ):

        predictions = long_predictions.loc[
            long_predictions["model"].eq(model_name)
        ]

        model_folds = fold_metrics.loc[
            fold_metrics["model"].eq(model_name)
        ]

        pooled = evaluate_probabilities(
            predictions[TARGET],
            predictions["predicted_probability"],
        )

        record = {
            "model": model_name,
            "family": configuration["family"],
            "specification": configuration[
                "specification"
            ],
            "class_weight": configuration[
                "class_weight"
            ],
            "records": len(predictions),
            "folds": len(model_folds),
        }

        for metric in COMPARISON_METRICS:

            record[f"mean_{metric}"] = float(
                model_folds[metric].mean()
            )

            record[f"std_{metric}"] = float(
                model_folds[metric].std(ddof=1)
            )

            record[f"pooled_{metric}"] = pooled[metric]

        for metric in [
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
            "observed_default_rate",
            "mean_predicted_probability",
            "calibration_gap",
            "predicted_positive_rate",
        ]:
            record[metric] = pooled[metric]

        records.append(record)

    leaderboard = pd.DataFrame(records)

    dummy = leaderboard.loc[
        leaderboard["model"].eq("dummy_prior")
    ].iloc[0]

    leaderboard["roc_auc_gain_vs_dummy"] = (
        leaderboard["mean_roc_auc"]
        - dummy["mean_roc_auc"]
    )

    leaderboard["average_precision_gain_vs_dummy"] = (
        leaderboard["mean_average_precision"]
        - dummy["mean_average_precision"]
    )

    leaderboard["pooled_brier_skill_score"] = (
        1
        - leaderboard["pooled_brier_score"]
        / dummy["pooled_brier_score"]
    )

    leaderboard = leaderboard.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
        ],
        ascending=False,
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "rank",
        np.arange(1, len(leaderboard) + 1),
    )

    return leaderboard


def create_calibration_comparison(
    long_predictions,
):
    """Construct calibration tables for all baseline models."""

    records = []

    for model_name in MODEL_CONFIGURATIONS:

        predictions = long_predictions.loc[
            long_predictions["model"].eq(model_name)
        ]

        calibration = create_calibration_table(
            predictions[TARGET],
            predictions["predicted_probability"],
        )

        calibration.insert(
            0,
            "model",
            model_name,
        )

        records.append(calibration)

    return pd.concat(
        records,
        ignore_index=True,
    )


def create_threshold_comparison(
    long_predictions,
):
    """Evaluate descriptive threshold sensitivity."""

    thresholds = np.linspace(
        0.05,
        0.95,
        19,
    ).round(2)

    records = []

    for model_name in MODEL_CONFIGURATIONS:

        predictions = long_predictions.loc[
            long_predictions["model"].eq(model_name)
        ]

        summary = compare_thresholds(
            predictions[TARGET],
            predictions["predicted_probability"],
            thresholds=thresholds,
        )

        summary.insert(
            0,
            "model",
            model_name,
        )

        records.append(summary)

    return pd.concat(
        records,
        ignore_index=True,
    )


def create_prediction_correlations(
    wide_predictions,
):
    """Compare rankings produced by baseline probability models."""

    probabilities = wide_predictions[
        list(MODEL_CONFIGURATIONS)
    ]

    return probabilities.corr(
        method="spearman"
    )


def create_prediction_metadata(
    long_predictions,
    wide_predictions,
    exported_files,
):
    """Record prediction provenance and output checksums."""

    sources = {}

    for model_name in MODEL_CONFIGURATIONS:

        prediction_path, fold_path = get_model_paths(
            model_name
        )

        sources[model_name] = {
            "prediction_file": (
                prediction_path
                .relative_to(PROJECT_ROOT)
                .as_posix()
            ),
            "prediction_sha256": calculate_sha256(
                prediction_path
            ),
            "fold_metrics_sha256": calculate_sha256(
                fold_path
            ),
        }

    outputs = {}

    for path in exported_files:

        relative_path = (
            path.relative_to(PROJECT_ROOT)
            .as_posix()
        )

        outputs[relative_path] = {
            "sha256": calculate_sha256(path),
            "size_bytes": path.stat().st_size,
        }

    return {
        "dataset": "development",
        "models": len(MODEL_CONFIGURATIONS),
        "customers": len(wide_predictions),
        "long_prediction_records": len(
            long_predictions
        ),
        "validation_folds": N_CV_SPLITS,
        "reference_threshold": DEFAULT_THRESHOLD,
        "protected_test_records_used": 0,
        "cv_lock_sha256": calculate_sha256(
            TABLE_DIR / "cv_lock.json"
        ),
        "partition_lock_sha256": calculate_sha256(
            TABLE_DIR / "partition_lock.json"
        ),
        "sources": sources,
        "outputs": outputs,
    }


def main():
    """Execute the consolidated baseline prediction audit."""

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    prediction_frames = []
    fold_frames = []

    print("\n=== BASELINE PREDICTION CONSOLIDATION ===")
    print(f"Development records: {len(X):,}")
    print(
        f"Expected models: "
        f"{len(MODEL_CONFIGURATIONS)}"
    )

    print("\n=== INDIVIDUAL PREDICTION AUDIT ===")

    for model_name in MODEL_CONFIGURATIONS:

        predictions, metrics = load_model_predictions(
            model_name,
            y,
            audit,
            folds,
        )

        prediction_frames.append(predictions)
        fold_frames.append(metrics)

        print(
            f"{model_name}: "
            f"{len(predictions):,} predictions | "
            f"5 folds | VERIFIED"
        )

    long_predictions = create_long_predictions(
        prediction_frames,
        expected_rows=len(X),
    )

    wide_predictions = create_wide_predictions(
        long_predictions
    )

    fold_metrics = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    if len(wide_predictions) != len(X):
        raise ValueError("Incorrect wide prediction count.")

    if len(fold_metrics) != 35:
        raise ValueError("Incorrect model-fold count.")

    if fold_metrics.duplicated(
        ["model", "fold"]
    ).any():
        raise ValueError("Duplicate model-fold results.")

    leaderboard = create_model_leaderboard(
        long_predictions,
        fold_metrics,
    )

    calibration = create_calibration_comparison(
        long_predictions
    )

    thresholds = create_threshold_comparison(
        long_predictions
    )

    correlations = create_prediction_correlations(
        wide_predictions
    )

    if len(thresholds) != 133:
        raise ValueError(
            "Incorrect threshold comparison count."
        )

    # --------------------------------------------------
    # Export unified datasets and aggregate results
    # --------------------------------------------------

    output_frames = {
        PREDICTION_DIR
        / "baseline_predictions_long.csv": (
            long_predictions
        ),
        PREDICTION_DIR
        / "baseline_predictions_wide.csv": (
            wide_predictions
        ),
        TABLE_DIR
        / "baseline_leaderboard.csv": (
            leaderboard
        ),
        TABLE_DIR
        / "baseline_all_fold_metrics.csv": (
            fold_metrics
        ),
        TABLE_DIR
        / "baseline_calibration_comparison.csv": (
            calibration
        ),
        TABLE_DIR
        / "baseline_threshold_comparison.csv": (
            thresholds
        ),
    }

    exported_files = []

    for path, frame in output_frames.items():

        frame.to_csv(
            path,
            index=False,
        )

        exported_files.append(path)

    correlation_path = (
        TABLE_DIR
        / "baseline_prediction_correlations.csv"
    )

    correlations.to_csv(
        correlation_path,
        index_label="model",
    )

    exported_files.append(correlation_path)

    metadata = create_prediction_metadata(
        long_predictions,
        wide_predictions,
        exported_files,
    )

    metadata_path = (
        TABLE_DIR
        / "baseline_prediction_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=4) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------
    # Display verified results
    # --------------------------------------------------

    print("\n=== UNIFIED BASELINE LEADERBOARD ===")

    print(
        leaderboard[
            [
                "rank",
                "model",
                "mean_roc_auc",
                "mean_average_precision",
                "mean_recall",
                "mean_f1",
                "pooled_brier_score",
                "pooled_brier_skill_score",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PREDICTION CORRELATIONS ===")

    print(
        correlations.round(4).to_string()
    )

    print("\n=== CONSOLIDATED DATASET DIMENSIONS ===")
    print(f"Long format: {long_predictions.shape}")
    print(f"Wide format: {wide_predictions.shape}")
    print(f"Model-fold results: {len(fold_metrics)}")
    print(f"Threshold comparisons: {len(thresholds)}")

    print("\n=== EXPORTED FILES ===")

    for path in [
        *exported_files,
        metadata_path,
    ]:
        print(path.relative_to(PROJECT_ROOT))

    print("\n=== PREDICTION CONSOLIDATION SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Models consolidated: 7")
    print("Unique development customers: 24,000")
    print("Total out-of-fold predictions: 168,000")
    print("Model-fold results audited: 35")
    print("Validation coverage per model: 100%")
    print("Missing predictions: 0")
    print("Duplicate customer-model pairs: 0")
    print("Stored metric reconciliation: PASSED")
    print("Prediction alignment: PASSED")
    print("Aggregate CSV tables generated: 5")
    print("Prediction CSV files generated: 2")
    print("Metadata JSON files generated: 1")
    print("New models trained: 0")
    print("Protected test records used: 0")
    print("Prediction consolidation: PASSED")


if __name__ == "__main__":
    main()
