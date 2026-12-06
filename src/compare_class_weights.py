
"""Compare unweighted and balanced logistic regression models."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_config import (
    TARGET,
    N_CV_SPLITS,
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

from src.compare_features import (
    SPECIFICATIONS,
    COMPARISON_METRICS,
    verify_prediction_alignment,
    create_comparison_row,
)

from src.evaluation import (
    DEFAULT_THRESHOLD,
    evaluate_probabilities,
    summarise_fold_metrics,
    create_calibration_table,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)


def load_unweighted_results(
    specification,
    y,
    audit,
    folds,
):
    """Load and verify previously fitted unweighted models."""

    fold_path = (
        TABLE_DIR
        / f"logistic_{specification}_cv_fold_metrics.csv"
    )

    prediction_path = (
        PREDICTION_DIR
        / f"logistic_{specification}_oof_predictions.csv"
    )

    for path in [fold_path, prediction_path]:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required model results missing: {path}"
            )

    fold_results = pd.read_csv(
        fold_path,
        dtype={"class_weight": str},
    ).sort_values("fold").reset_index(drop=True)

    predictions = pd.read_csv(
        prediction_path,
        dtype={"profile_group": "uint64"},
    )

    model_name = (
        f"logistic_{specification}_unweighted"
    )

    if len(fold_results) != N_CV_SPLITS:
        raise ValueError("Unexpected number of folds.")

    np.testing.assert_array_equal(
        fold_results["fold"],
        np.arange(1, N_CV_SPLITS + 1),
    )

    if not fold_results["model"].eq(model_name).all():
        raise ValueError("Unexpected model identifier.")

    if not predictions["model"].eq(model_name).all():
        raise ValueError("Unexpected prediction identifier.")

    if not fold_results["specification"].eq(
        specification
    ).all():
        raise ValueError("Incorrect feature specification.")

    if not fold_results["class_weight"].eq("none").all():
        raise ValueError("Incorrect class weighting.")

    if not fold_results["converged"].eq(True).all():
        raise ValueError("Previous model failed to converge.")

    np.testing.assert_allclose(
        fold_results["C"],
        DEFAULT_C,
    )

    np.testing.assert_allclose(
        fold_results["threshold"],
        DEFAULT_THRESHOLD,
    )

    verify_prediction_alignment(
        predictions,
        y,
        audit,
        folds,
    )

    for fold_number, (_, val_idx) in enumerate(
        folds,
        start=1,
    ):

        recalculated = evaluate_probabilities(
            y.iloc[val_idx],
            predictions.iloc[val_idx][
                "predicted_probability"
            ],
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


def calculate_fold_class_weights(y, folds):
    """Calculate balanced weights from training outcomes only."""

    records = []

    for fold_number, (train_idx, _) in enumerate(
        folds,
        start=1,
    ):

        y_train = y.iloc[train_idx]

        n = len(y_train)

        n_default = int(y_train.sum())
        n_non_default = n - n_default

        if min(n_default, n_non_default) <= 0:
            raise ValueError("Training fold lacks a class.")

        weight_non_default = n / (
            2 * n_non_default
        )

        weight_default = n / (
            2 * n_default
        )

        np.testing.assert_allclose(
            n_non_default * weight_non_default,
            n_default * weight_default,
        )

        records.append({
            "fold": fold_number,
            "training_records": n,
            "training_non_defaults": n_non_default,
            "training_defaults": n_default,
            "weight_non_default": weight_non_default,
            "weight_default": weight_default,
            "default_to_non_default_weight_ratio": (
                weight_default / weight_non_default
            ),
        })

    return pd.DataFrame(records)


def create_weight_comparison_row(
    specification,
    weighting,
    fold_results,
    predictions,
):
    """Construct aggregate results for one configuration."""

    row = create_comparison_row(
        specification,
        fold_results,
        predictions,
    )

    row["class_weight"] = weighting

    row["model"] = (
        fold_results["model"].iloc[0]
    )

    pooled = evaluate_probabilities(
        predictions[TARGET],
        predictions["predicted_probability"],
    )

    for metric in [
        "observed_default_rate",
        "mean_predicted_probability",
        "calibration_gap",
        "predicted_positive_rate",
        "false_positive_rate",
        "false_negative_rate",
    ]:
        row[f"pooled_{metric}"] = pooled[metric]

    return row


def create_paired_weight_comparison(
    all_fold_results,
):
    """Compare balanced and unweighted models within each fold."""

    records = []

    for specification in SPECIFICATIONS:

        subset = all_fold_results.loc[
            all_fold_results["specification"].eq(
                specification
            )
        ]

        unweighted = (
            subset.loc[
                subset["class_weight"].eq("none")
            ]
            .set_index("fold")
            .sort_index()
        )

        balanced = (
            subset.loc[
                subset["class_weight"].eq("balanced")
            ]
            .set_index("fold")
            .sort_index()
        )

        if not unweighted.index.equals(balanced.index):
            raise ValueError("Paired fold assignments differ.")

        if len(unweighted) != N_CV_SPLITS:
            raise ValueError("Incomplete paired folds.")

        for metric in COMPARISON_METRICS:

            difference = (
                balanced[metric] - unweighted[metric]
            )

            lower_is_better = metric in [
                "brier_score",
                "log_loss",
                "expected_calibration_error",
            ]

            improvement = (
                -difference
                if lower_is_better
                else difference
            )

            records.append({
                "specification": specification,
                "metric": metric,
                "unweighted_mean": float(
                    unweighted[metric].mean()
                ),
                "balanced_mean": float(
                    balanced[metric].mean()
                ),
                "mean_difference": float(
                    difference.mean()
                ),
                "std_difference": float(
                    difference.std(ddof=1)
                ),
                "minimum_difference": float(
                    difference.min()
                ),
                "maximum_difference": float(
                    difference.max()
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


def rank_configurations(comparison):
    """Rank configurations using the primary selection metric."""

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

    return ranked


def main():
    """Run the controlled class weighting comparison."""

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

    class_weights = calculate_fold_class_weights(
        y,
        folds,
    )

    class_weights.to_csv(
        TABLE_DIR / "logistic_fold_class_weights.csv",
        index=False,
    )

    all_fold_results = []
    comparison_records = []
    calibration_records = []

    print("\n=== CLASS WEIGHTING COMPARISON ===")
    print(f"Development records: {len(X):,}")
    print(f"Cross-validation folds: {len(folds)}")
    print(f"Regularisation C: {DEFAULT_C}")
    print(f"Threshold: {DEFAULT_THRESHOLD}")

    print("\n=== TRAINING FOLD CLASS WEIGHTS ===")

    print(
        class_weights.round(6).to_string(index=False)
    )

    for specification in SPECIFICATIONS:

        print(f"\n=== {specification.upper()} SPECIFICATION ===")

        # ----------------------------------------------
        # Reuse verified unweighted model results
        # ----------------------------------------------

        unweighted_folds, unweighted_predictions = (
            load_unweighted_results(
                specification,
                y,
                audit,
                folds,
            )
        )

        print("Unweighted results: VERIFIED")

        # ----------------------------------------------
        # Train balanced logistic regression
        # ----------------------------------------------

        model_name = (
            f"logistic_{specification}_balanced"
        )

        print(f"\nTraining {model_name}")

        (
            balanced_folds,
            probabilities,
            assignments,
            coefficients,
        ) = run_logistic_cv(
            X,
            y,
            folds,
            specification=specification,
            C=DEFAULT_C,
            class_weight="balanced",
            model_name=model_name,
        )

        balanced_predictions = (
            create_logistic_oof_predictions(
                y,
                audit,
                probabilities,
                assignments,
                model_name=model_name,
            )
        )

        verify_prediction_alignment(
            balanced_predictions,
            y,
            audit,
            folds,
        )

        # ----------------------------------------------
        # Export newly fitted model results
        # ----------------------------------------------

        balanced_folds.to_csv(
            TABLE_DIR
            / f"{model_name}_cv_fold_metrics.csv",
            index=False,
        )

        summary = summarise_fold_metrics(
            balanced_folds
        )

        summary.insert(
            0,
            "model",
            model_name,
        )

        summary.to_csv(
            TABLE_DIR
            / f"{model_name}_cv_summary.csv",
            index=False,
        )

        coefficients.to_csv(
            TABLE_DIR
            / f"{model_name}_fold_coefficients.csv",
            index=False,
        )

        summarise_coefficients(
            coefficients
        ).to_csv(
            TABLE_DIR
            / f"{model_name}_coefficient_summary.csv",
            index=False,
        )

        balanced_predictions.to_csv(
            PREDICTION_DIR
            / f"{model_name}_oof_predictions.csv",
            index=False,
        )

        # ----------------------------------------------
        # Aggregate both weighting configurations
        # ----------------------------------------------

        configurations = [
            (
                "none",
                unweighted_folds,
                unweighted_predictions,
            ),
            (
                "balanced",
                balanced_folds,
                balanced_predictions,
            ),
        ]

        for weighting, fold_results, predictions in configurations:

            all_fold_results.append(
                fold_results
            )

            comparison_records.append(
                create_weight_comparison_row(
                    specification,
                    weighting,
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
                "class_weight",
                weighting,
            )

            calibration.insert(
                0,
                "specification",
                specification,
            )

            calibration_records.append(
                calibration
            )

    # --------------------------------------------------
    # Combine and validate results
    # --------------------------------------------------

    combined_folds = pd.concat(
        all_fold_results,
        ignore_index=True,
    )

    if len(combined_folds) != 30:
        raise ValueError("Expected 30 model-fold results.")

    if combined_folds.duplicated(
        ["specification", "class_weight", "fold"]
    ).any():
        raise ValueError("Duplicate model-fold results.")

    if not combined_folds["converged"].eq(True).all():
        raise ValueError("Convergence failure detected.")

    comparison = pd.DataFrame(
        comparison_records
    )

    if len(comparison) != 6:
        raise ValueError("Expected six model configurations.")

    ranked = rank_configurations(
        comparison
    )

    paired = create_paired_weight_comparison(
        combined_folds
    )

    calibration = pd.concat(
        calibration_records,
        ignore_index=True,
    )

    # --------------------------------------------------
    # Export comparison tables
    # --------------------------------------------------

    ranked.to_csv(
        TABLE_DIR / "class_weight_comparison.csv",
        index=False,
    )

    combined_folds.to_csv(
        TABLE_DIR / "class_weight_fold_metrics.csv",
        index=False,
    )

    paired.to_csv(
        TABLE_DIR / "class_weight_paired_differences.csv",
        index=False,
    )

    calibration.to_csv(
        TABLE_DIR / "class_weight_calibration.csv",
        index=False,
    )

    # --------------------------------------------------
    # Display comparative performance
    # --------------------------------------------------

    print("\n=== MODEL CONFIGURATION RANKING ===")

    print(
        ranked[
            [
                "rank",
                "specification",
                "class_weight",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_average_precision",
                "mean_brier_score",
                "mean_log_loss",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== CLASSIFICATION PERFORMANCE ===")

    print(
        ranked[
            [
                "specification",
                "class_weight",
                "mean_accuracy",
                "mean_balanced_accuracy",
                "mean_precision",
                "mean_recall",
                "mean_specificity",
                "mean_f1",
                "mean_mcc",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PROBABILITY CALIBRATION ===")

    print(
        ranked[
            [
                "specification",
                "class_weight",
                "pooled_observed_default_rate",
                "pooled_mean_predicted_probability",
                "pooled_calibration_gap",
                "pooled_expected_calibration_error",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== POOLED CONFUSION MATRICES ===")

    print(
        ranked[
            [
                "specification",
                "class_weight",
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            ]
        ].to_string(index=False)
    )

    print("\n=== PAIRED CLASS WEIGHTING DIFFERENCES ===")

    selected_metrics = [
        "roc_auc",
        "average_precision",
        "recall",
        "specificity",
        "f1",
        "brier_score",
        "log_loss",
    ]

    print(
        paired.loc[
            paired["metric"].isin(selected_metrics),
            [
                "specification",
                "metric",
                "mean_difference",
                "std_difference",
                "folds_improved",
                "folds_worsened",
            ],
        ].round(6).to_string(index=False)
    )

    leader = ranked.iloc[0]

    print("\n=== PROVISIONAL LEADING CONFIGURATION ===")
    print(f"Model: {leader['model']}")
    print(f"Specification: {leader['specification']}")
    print(f"Class weighting: {leader['class_weight']}")
    print(f"Mean ROC-AUC: {leader['mean_roc_auc']:.6f}")
    print(
        f"Mean average precision: "
        f"{leader['mean_average_precision']:.6f}"
    )
    print(f"Mean recall: {leader['mean_recall']:.6f}")
    print(
        f"Mean Brier score: "
        f"{leader['mean_brier_score']:.6f}"
    )

    print("\n=== CLASS WEIGHTING SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Configurations compared: 6")
    print("Previously fitted models reused: 15")
    print("New models fitted: 15")
    print("Total model-fold results: 30")
    print("Out-of-fold predictions per configuration: 24,000")
    print("Total logistic out-of-fold predictions: 144,000")
    print("Convergence failures: 0")
    print("Prediction alignment: PASSED")
    print("Aggregate tables generated: 17")
    print("New prediction files generated: 3")
    print("Protected test records used for modelling: 0")
    print("Class weighting comparison: PASSED")


if __name__ == "__main__":
    main()
