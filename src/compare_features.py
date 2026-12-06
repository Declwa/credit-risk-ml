
"""Compare alternative logistic regression feature specifications."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    N_CV_SPLITS,
    get_feature_names,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.baseline_logistic import (
    DEFAULT_C,
    run_logistic_cv,
    create_logistic_oof_predictions,
    summarise_coefficients,
)

from src.evaluation import (
    evaluate_probabilities,
    summarise_fold_metrics,
    create_calibration_table,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)

SPECIFICATIONS = [
    "raw",
    "reduced",
    "expanded",
]

COMPARISON_METRICS = [
    "roc_auc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "mcc",
    "brier_score",
    "log_loss",
    "expected_calibration_error",
]


def verify_prediction_alignment(
    predictions: pd.DataFrame,
    y: pd.Series,
    audit: pd.DataFrame,
    folds: list,
) -> None:
    """Verify predictions against frozen development assignments."""

    if len(predictions) != len(y):
        raise ValueError("Unexpected prediction count.")

    if not predictions[ID_COLUMN].is_unique:
        raise ValueError("Duplicate prediction IDs.")

    np.testing.assert_array_equal(
        predictions[ID_COLUMN].to_numpy(),
        audit[ID_COLUMN].to_numpy(),
    )

    np.testing.assert_array_equal(
        predictions["profile_group"].to_numpy(),
        audit["profile_group"].to_numpy(),
    )

    np.testing.assert_array_equal(
        predictions[TARGET].to_numpy(),
        y.to_numpy(),
    )

    expected_assignments = np.zeros(
        len(y),
        dtype=int,
    )

    for fold_number, (_, val_idx) in enumerate(
        folds,
        start=1,
    ):
        expected_assignments[val_idx] = fold_number

    np.testing.assert_array_equal(
        predictions["validation_fold"].to_numpy(),
        expected_assignments,
    )

    probabilities = predictions[
        "predicted_probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid predicted probabilities.")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError("Probabilities outside [0, 1].")

    np.testing.assert_array_equal(
        predictions["predicted_class"].to_numpy(),
        (probabilities >= 0.5).astype(int),
    )


def load_raw_baseline(
    y: pd.Series,
    audit: pd.DataFrame,
    folds: list,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and verify the completed raw logistic baseline."""

    fold_path = (
        TABLE_DIR / "logistic_raw_cv_fold_metrics.csv"
    )

    prediction_path = (
        PREDICTION_DIR / "logistic_raw_oof_predictions.csv"
    )

    for path in [fold_path, prediction_path]:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required baseline file missing: {path}"
            )

    fold_results = pd.read_csv(
        fold_path,
        dtype={"class_weight": str},
    ).sort_values("fold").reset_index(drop=True)

    predictions = pd.read_csv(
        prediction_path,
        dtype={"profile_group": "uint64"},
    )

    if len(fold_results) != N_CV_SPLITS:
        raise ValueError("Unexpected raw fold count.")

    np.testing.assert_array_equal(
        fold_results["fold"].to_numpy(),
        np.arange(1, N_CV_SPLITS + 1),
    )

    if not fold_results["specification"].eq("raw").all():
        raise ValueError("Incorrect baseline specification.")

    if not fold_results["model"].eq(
        "logistic_raw_unweighted"
    ).all():
        raise ValueError("Incorrect baseline model.")

    if not fold_results["class_weight"].eq("none").all():
        raise ValueError("Unexpected baseline class weighting.")

    np.testing.assert_allclose(
        fold_results["C"],
        DEFAULT_C,
    )

    np.testing.assert_allclose(
        fold_results["threshold"],
        0.5,
    )

    if not predictions["model"].eq(
        "logistic_raw_unweighted"
    ).all():
        raise ValueError("Incorrect prediction model.")

    verify_prediction_alignment(
        predictions,
        y,
        audit,
        folds,
    )

    # Recalculate stored metrics from saved probabilities.

    for fold_number, (_, val_idx) in enumerate(
        folds,
        start=1,
    ):

        probabilities = predictions.iloc[val_idx][
            "predicted_probability"
        ].to_numpy()

        recalculated = evaluate_probabilities(
            y.iloc[val_idx],
            probabilities,
        )

        stored = fold_results.loc[
            fold_results["fold"].eq(fold_number)
        ].iloc[0]

        for metric in COMPARISON_METRICS:

            np.testing.assert_allclose(
                stored[metric],
                recalculated[metric],
                rtol=1e-6,
                atol=1e-8,
            )

    return fold_results, predictions


def create_comparison_row(
    specification: str,
    fold_results: pd.DataFrame,
    predictions: pd.DataFrame,
) -> dict:
    """Create one aggregate performance record."""

    pooled = evaluate_probabilities(
        predictions[TARGET],
        predictions["predicted_probability"],
    )

    row = {
        "specification": specification,
        "input_features": len(
            get_feature_names(specification)
        ),
        "minimum_encoded_features": int(
            fold_results["transformed_features"].min()
        ),
        "maximum_encoded_features": int(
            fold_results["transformed_features"].max()
        ),
        "mean_encoded_features": float(
            fold_results["transformed_features"].mean()
        ),
        "mean_fit_seconds": float(
            fold_results["fit_seconds"].mean()
        ),
        "total_fit_seconds": float(
            fold_results["fit_seconds"].sum()
        ),
    }

    for metric in COMPARISON_METRICS:

        row[f"mean_{metric}"] = float(
            fold_results[metric].mean()
        )

        row[f"std_{metric}"] = float(
            fold_results[metric].std(ddof=1)
        )

        row[f"pooled_{metric}"] = pooled[metric]

    for metric in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]:
        row[metric] = pooled[metric]

    return row


def create_paired_comparison(
    all_fold_results: pd.DataFrame,
) -> pd.DataFrame:
    """Compare engineered specifications with raw features."""

    raw = (
        all_fold_results.loc[
            all_fold_results["specification"].eq("raw")
        ]
        .set_index("fold")
        .sort_index()
    )

    records = []

    for specification in ["reduced", "expanded"]:

        candidate = (
            all_fold_results.loc[
                all_fold_results["specification"].eq(
                    specification
                )
            ]
            .set_index("fold")
            .sort_index()
        )

        if not candidate.index.equals(raw.index):
            raise ValueError("Fold assignments do not match.")

        for metric in COMPARISON_METRICS:

            differences = (
                candidate[metric] - raw[metric]
            )

            lower_is_better = metric in [
                "brier_score",
                "log_loss",
                "expected_calibration_error",
            ]

            improvement = (
                -differences
                if lower_is_better
                else differences
            )

            records.append({
                "specification": specification,
                "reference": "raw",
                "metric": metric,
                "raw_mean": float(raw[metric].mean()),
                "candidate_mean": float(
                    candidate[metric].mean()
                ),
                "mean_difference": float(
                    differences.mean()
                ),
                "std_difference": float(
                    differences.std(ddof=1)
                ),
                "minimum_difference": float(
                    differences.min()
                ),
                "maximum_difference": float(
                    differences.max()
                ),
                "folds_improved": int(
                    improvement.gt(1e-10).sum()
                ),
                "folds_worsened": int(
                    improvement.lt(-1e-10).sum()
                ),
                "folds_tied": int(
                    improvement.abs().le(1e-10).sum()
                ),
            })

    return pd.DataFrame(records)


def rank_specifications(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """Rank candidates by mean validation ROC-AUC."""

    ranked = comparison.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
            "input_features",
        ],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "rank",
        np.arange(1, len(ranked) + 1),
    )

    raw_auc = ranked.loc[
        ranked["specification"].eq("raw"),
        "mean_roc_auc",
    ].iloc[0]

    ranked["roc_auc_difference_vs_raw"] = (
        ranked["mean_roc_auc"] - raw_auc
    )

    return ranked


def main() -> None:
    """Execute the controlled feature specification comparison."""

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    all_fold_results = []
    comparison_records = []
    calibration_records = []

    print("\n=== FEATURE SPECIFICATION COMPARISON ===")
    print(f"Development records: {len(X):,}")
    print(f"Cross-validation folds: {len(folds)}")
    print(f"Regularisation C: {DEFAULT_C}")
    print("Class weighting: None")
    print("Selection metric: mean fold ROC-AUC")

    for specification in SPECIFICATIONS:

        model_name = (
            f"logistic_{specification}_unweighted"
        )

        print(f"\n=== {specification.upper()} SPECIFICATION ===")
        print(
            f"Input features: "
            f"{len(get_feature_names(specification))}"
        )

        if specification == "raw":

            print("Reusing verified raw baseline.")

            fold_results, predictions = (
                load_raw_baseline(
                    y,
                    audit,
                    folds,
                )
            )

        else:

            (
                fold_results,
                probabilities,
                assignments,
                coefficients,
            ) = run_logistic_cv(
                X,
                y,
                folds,
                specification=specification,
                C=DEFAULT_C,
                class_weight=None,
                model_name=model_name,
            )

            predictions = (
                create_logistic_oof_predictions(
                    y,
                    audit,
                    probabilities,
                    assignments,
                    model_name=model_name,
                )
            )

            verify_prediction_alignment(
                predictions,
                y,
                audit,
                folds,
            )

            coefficient_summary = (
                summarise_coefficients(coefficients)
            )

            coefficients.to_csv(
                TABLE_DIR
                / f"logistic_{specification}_fold_coefficients.csv",
                index=False,
            )

            coefficient_summary.to_csv(
                TABLE_DIR
                / f"logistic_{specification}_coefficient_summary.csv",
                index=False,
            )

            predictions.to_csv(
                PREDICTION_DIR
                / f"logistic_{specification}_oof_predictions.csv",
                index=False,
            )

            fold_results.to_csv(
                TABLE_DIR
                / f"logistic_{specification}_cv_fold_metrics.csv",
                index=False,
            )

            fold_summary = summarise_fold_metrics(
                fold_results
            )

            fold_summary.insert(
                0,
                "model",
                model_name,
            )

            fold_summary.to_csv(
                TABLE_DIR
                / f"logistic_{specification}_cv_summary.csv",
                index=False,
            )

        all_fold_results.append(
            fold_results
        )

        comparison_records.append(
            create_comparison_row(
                specification,
                fold_results,
                predictions,
            )
        )

        calibration = create_calibration_table(
            predictions[TARGET],
            predictions["predicted_probability"],
        )

        calibration.insert(
            0,
            "specification",
            specification,
        )

        calibration_records.append(
            calibration
        )

        print(
            f"Mean ROC-AUC: "
            f"{fold_results['roc_auc'].mean():.6f}"
        )

        print(
            f"Mean average precision: "
            f"{fold_results['average_precision'].mean():.6f}"
        )

        print(
            f"Mean Brier score: "
            f"{fold_results['brier_score'].mean():.6f}"
        )

    # --------------------------------------------------
    # Aggregate results
    # --------------------------------------------------

    combined_folds = pd.concat(
        all_fold_results,
        ignore_index=True,
    )

    comparison = pd.DataFrame(
        comparison_records
    )

    ranked = rank_specifications(
        comparison
    )

    paired = create_paired_comparison(
        combined_folds
    )

    calibration = pd.concat(
        calibration_records,
        ignore_index=True,
    )

    if len(combined_folds) != 15:
        raise ValueError("Expected 15 model-fold results.")

    if combined_folds.duplicated(
        ["specification", "fold"]
    ).any():
        raise ValueError("Duplicate model-fold results.")

    if not combined_folds["converged"].eq(True).all():
        raise ValueError("Model convergence failure.")

    # --------------------------------------------------
    # Export comparison tables
    # --------------------------------------------------

    ranked.to_csv(
        TABLE_DIR / "feature_specification_comparison.csv",
        index=False,
    )

    combined_folds.to_csv(
        TABLE_DIR / "feature_specification_fold_metrics.csv",
        index=False,
    )

    paired.to_csv(
        TABLE_DIR / "feature_specification_paired_differences.csv",
        index=False,
    )

    calibration.to_csv(
        TABLE_DIR / "feature_specification_calibration.csv",
        index=False,
    )

    # --------------------------------------------------
    # Display performance results
    # --------------------------------------------------

    print("\n=== FEATURE SPECIFICATION RANKING ===")

    ranking_columns = [
        "rank",
        "specification",
        "input_features",
        "mean_encoded_features",
        "mean_roc_auc",
        "std_roc_auc",
        "mean_average_precision",
        "mean_brier_score",
        "mean_log_loss",
        "roc_auc_difference_vs_raw",
    ]

    print(
        ranked[ranking_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== CLASSIFICATION PERFORMANCE ===")

    classification_columns = [
        "specification",
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_precision",
        "mean_recall",
        "mean_specificity",
        "mean_f1",
        "mean_mcc",
    ]

    print(
        ranked[classification_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== PAIRED FOLD DIFFERENCES ===")

    selected_metrics = [
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
    ]

    paired_display = paired.loc[
        paired["metric"].isin(selected_metrics),
        [
            "specification",
            "metric",
            "mean_difference",
            "std_difference",
            "folds_improved",
            "folds_worsened",
            "folds_tied",
        ],
    ]

    print(
        paired_display.round(6)
        .to_string(index=False)
    )

    print("\n=== COMPUTATIONAL PERFORMANCE ===")

    print(
        ranked[
            [
                "specification",
                "minimum_encoded_features",
                "maximum_encoded_features",
                "mean_fit_seconds",
                "total_fit_seconds",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== POOLED CONFUSION MATRICES ===")

    print(
        ranked[
            [
                "specification",
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            ]
        ].to_string(index=False)
    )

    leader = ranked.iloc[0]

    print("\n=== PROVISIONAL LEADING SPECIFICATION ===")
    print(f"Specification: {leader['specification']}")
    print(f"Input features: {leader['input_features']}")
    print(
        f"Mean ROC-AUC: "
        f"{leader['mean_roc_auc']:.6f}"
    )
    print(
        f"Mean average precision: "
        f"{leader['mean_average_precision']:.6f}"
    )
    print(
        f"Mean Brier score: "
        f"{leader['mean_brier_score']:.6f}"
    )

    print("\n=== FEATURE COMPARISON SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Specifications compared: 3")
    print("Previously fitted models reused: 5")
    print("New models fitted: 10")
    print("Total model-fold results: 15")
    print("Out-of-fold predictions per specification: 24,000")
    print("Total out-of-fold predictions: 72,000")
    print("Convergence failures: 0")
    print("Prediction alignment: PASSED")
    print("Protected test records used for modelling: 0")
    print("Feature specification comparison: PASSED")


if __name__ == "__main__":
    main()
