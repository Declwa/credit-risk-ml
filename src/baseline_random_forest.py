
"""Cross-validated Random Forest baselines for credit risk prediction."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    RANDOM_STATE,
    N_CV_SPLITS,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.model_training import (
    ModelCVResult,
    run_model_cv,
    summarise_model_result,
)

from src.compare_features import (
    verify_prediction_alignment,
)

from src.evaluation import (
    evaluate_probabilities,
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

RF_PARAMETERS = {
    "n_estimators": 300,
    "criterion": "gini",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "bootstrap": True,
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# --------------------------------------------------
# Result verification
# --------------------------------------------------


def verify_random_forest_result(
    result: ModelCVResult,
    y,
    audit,
    folds,
):
    """Verify Random Forest outputs and fitted tree diagnostics."""

    if result.model_family != "random_forest":
        raise ValueError("Incorrect model family.")

    if len(result.fold_metrics) != N_CV_SPLITS:
        raise ValueError("Unexpected model-fold count.")

    if len(result.oof_predictions) != len(y):
        raise ValueError("Incomplete OOF predictions.")

    verify_prediction_alignment(
        result.oof_predictions,
        y,
        audit,
        folds,
    )

    expected_trees = RF_PARAMETERS["n_estimators"]

    if not result.fold_metrics["fitted_trees"].eq(
        expected_trees
    ).all():
        raise ValueError(
            "Unexpected number of fitted trees."
        )

    diagnostics = [
        "mean_tree_depth",
        "mean_tree_leaves",
        "training_roc_auc",
        "roc_auc_generalisation_gap",
    ]

    if not np.isfinite(
        result.fold_metrics[diagnostics]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Invalid Random Forest diagnostics."
        )

    if not result.fold_metrics[
        "mean_tree_depth"
    ].gt(0).all():
        raise ValueError("Invalid tree depths.")

    if not result.fold_metrics[
        "mean_tree_leaves"
    ].ge(1).all():
        raise ValueError("Invalid tree leaf counts.")

    recalculated = evaluate_probabilities(
        result.oof_predictions[TARGET],
        result.oof_predictions[
            "predicted_probability"
        ],
    )

    for metric, value in recalculated.items():

        np.testing.assert_allclose(
            value,
            result.pooled_metrics[metric],
            rtol=1e-9,
            atol=1e-12,
        )

    if result.calibration["customers"].sum() != len(y):
        raise ValueError(
            "Incomplete calibration table coverage."
        )


# --------------------------------------------------
# Individual model export
# --------------------------------------------------


def export_random_forest_result(
    result: ModelCVResult,
):
    """Export model metrics, predictions and configuration."""

    prefix = result.model_name

    result.fold_metrics.to_csv(
        TABLE_DIR / f"{prefix}_cv_fold_metrics.csv",
        index=False,
    )

    result.fold_summary.to_csv(
        TABLE_DIR / f"{prefix}_cv_summary.csv",
        index=False,
    )

    pd.DataFrame([{
        "model": prefix,
        **result.pooled_metrics,
    }]).to_csv(
        TABLE_DIR / f"{prefix}_oof_metrics.csv",
        index=False,
    )

    result.calibration.to_csv(
        TABLE_DIR / f"{prefix}_calibration.csv",
        index=False,
    )

    result.oof_predictions.to_csv(
        PREDICTION_DIR / f"{prefix}_oof_predictions.csv",
        index=False,
    )

    configuration_path = (
        TABLE_DIR / f"{prefix}_configuration.json"
    )

    configuration_path.write_text(
        json.dumps(
            result.configuration,
            indent=4,
            default=str,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


# --------------------------------------------------
# Aggregate performance comparison
# --------------------------------------------------


def create_random_forest_comparison(
    results: list[ModelCVResult],
) -> pd.DataFrame:
    """Rank Random Forest specifications."""

    if len(results) != len(SPECIFICATIONS):
        raise ValueError(
            "Incomplete Random Forest comparison."
        )

    records = []

    for result in results:

        row = summarise_model_result(result)

        row["mean_tree_depth"] = float(
            result.fold_metrics[
                "mean_tree_depth"
            ].mean()
        )

        row["mean_tree_leaves"] = float(
            result.fold_metrics[
                "mean_tree_leaves"
            ].mean()
        )

        row["trees_per_fold"] = int(
            result.fold_metrics[
                "fitted_trees"
            ].iloc[0]
        )

        row["class_weight"] = "none"

        records.append(row)

    comparison = pd.DataFrame(records)

    if set(comparison["specification"]) != set(
        SPECIFICATIONS
    ):
        raise ValueError(
            "Unexpected feature specifications."
        )

    comparison = comparison.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
            "input_features",
        ],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "rank",
        np.arange(1, len(comparison) + 1),
    )

    raw_auc = comparison.loc[
        comparison["specification"].eq("raw"),
        "mean_roc_auc",
    ].iloc[0]

    comparison["roc_auc_difference_vs_raw"] = (
        comparison["mean_roc_auc"] - raw_auc
    )

    return comparison


def compare_with_existing_baselines(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """Compare Random Forest with verified statistical baselines."""

    baseline_path = (
        TABLE_DIR / "baseline_leaderboard.csv"
    )

    if not baseline_path.is_file():
        raise FileNotFoundError(
            "Baseline leaderboard is missing."
        )

    baseline = pd.read_csv(baseline_path)

    if len(baseline) != 7:
        raise ValueError(
            "Unexpected statistical baseline count."
        )

    dummy = baseline.loc[
        baseline["model"].eq("dummy_prior")
    ].iloc[0]

    logistic = baseline.loc[
        baseline["family"].eq("logistic")
    ]

    best_logistic = logistic.sort_values(
        "mean_roc_auc",
        ascending=False,
    ).iloc[0]

    best_unweighted = logistic.loc[
        logistic["class_weight"].eq("none")
    ].sort_values(
        "mean_roc_auc",
        ascending=False,
    ).iloc[0]

    records = []

    for row in comparison.to_dict("records"):

        records.append({
            "model": row["model"],
            "specification": row["specification"],
            "mean_roc_auc": row["mean_roc_auc"],
            "mean_average_precision": (
                row["mean_average_precision"]
            ),
            "pooled_brier_score": (
                row["pooled_brier_score"]
            ),
            "best_logistic_model": (
                best_logistic["model"]
            ),
            "roc_auc_difference_vs_best_logistic": (
                row["mean_roc_auc"]
                - best_logistic["mean_roc_auc"]
            ),
            "best_unweighted_logistic_model": (
                best_unweighted["model"]
            ),
            "roc_auc_difference_vs_unweighted_logistic": (
                row["mean_roc_auc"]
                - best_unweighted["mean_roc_auc"]
            ),
            "ap_difference_vs_unweighted_logistic": (
                row["mean_average_precision"]
                - best_unweighted[
                    "mean_average_precision"
                ]
            ),
            "pooled_brier_skill_score": (
                1
                - row["pooled_brier_score"]
                / dummy["pooled_brier_score"]
            ),
        })

    return pd.DataFrame(records)


def create_paired_logistic_comparison(
    results: list[ModelCVResult],
) -> pd.DataFrame:
    """Compare equivalent feature specifications within folds."""

    baseline_folds = pd.read_csv(
        TABLE_DIR / "baseline_all_fold_metrics.csv"
    )

    metrics = [
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
        "recall",
        "specificity",
        "f1",
    ]

    records = []

    for result in results:

        reference_model = (
            f"logistic_{result.specification}_unweighted"
        )

        reference = (
            baseline_folds.loc[
                baseline_folds["model"].eq(
                    reference_model
                )
            ]
            .set_index("fold")
            .sort_index()
        )

        candidate = (
            result.fold_metrics
            .set_index("fold")
            .sort_index()
        )

        if not candidate.index.equals(
            reference.index
        ):
            raise ValueError(
                "Paired validation folds differ."
            )

        for metric in metrics:

            differences = (
                candidate[metric]
                - reference[metric]
            )

            improvement = (
                -differences
                if metric in [
                    "brier_score",
                    "log_loss",
                ]
                else differences
            )

            records.append({
                "model": result.model_name,
                "reference": reference_model,
                "specification": result.specification,
                "metric": metric,
                "random_forest_mean": float(
                    candidate[metric].mean()
                ),
                "logistic_mean": float(
                    reference[metric].mean()
                ),
                "mean_difference": float(
                    differences.mean()
                ),
                "std_difference": float(
                    differences.std(ddof=1)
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


# --------------------------------------------------
# Main experiment
# --------------------------------------------------


def main():
    """Train three Random Forest baseline configurations."""

    start = time.perf_counter()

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

    print("\n=== RANDOM FOREST BASELINE ===")
    print(f"Development records: {len(X):,}")
    print(f"Validation folds: {len(folds)}")
    print(f"Feature specifications: {len(SPECIFICATIONS)}")

    print("\n=== RANDOM FOREST PARAMETERS ===")

    for parameter, value in RF_PARAMETERS.items():

        print(f"{parameter}: {value}")

    results = []

    for specification in SPECIFICATIONS:

        model_name = (
            f"random_forest_{specification}_baseline"
        )

        print(
            f"\n=== {specification.upper()} SPECIFICATION ==="
        )

        result = run_model_cv(
            X=X,
            y=y,
            groups=groups,
            audit=audit,
            folds=folds,
            model_family="random_forest",
            specification=specification,
            model_name=model_name,
            parameters=RF_PARAMETERS,
            verbose=True,
        )

        verify_random_forest_result(
            result,
            y,
            audit,
            folds,
        )

        export_random_forest_result(result)

        results.append(result)

        summary = summarise_model_result(
            result
        )

        print(
            f"Mean validation ROC-AUC: "
            f"{summary['mean_roc_auc']:.6f}"
        )

        print(
            f"Mean training ROC-AUC: "
            f"{summary['mean_training_roc_auc']:.6f}"
        )

        print(
            f"Mean generalisation gap: "
            f"{summary['mean_generalisation_gap']:.6f}"
        )

        print(
            f"Mean average precision: "
            f"{summary['mean_average_precision']:.6f}"
        )

        print(
            f"Mean Brier score: "
            f"{summary['mean_brier_score']:.6f}"
        )

    # --------------------------------------------------
    # Combine model results
    # --------------------------------------------------

    comparison = create_random_forest_comparison(
        results
    )

    baseline_comparison = (
        compare_with_existing_baselines(
            comparison
        )
    )

    paired_comparison = (
        create_paired_logistic_comparison(
            results
        )
    )

    combined_folds = pd.concat(
        [
            result.fold_metrics
            for result in results
        ],
        ignore_index=True,
    )

    combined_predictions = pd.concat(
        [
            result.oof_predictions
            for result in results
        ],
        ignore_index=True,
    )

    if len(combined_folds) != 15:
        raise ValueError(
            "Expected 15 Random Forest model-fold results."
        )

    if len(combined_predictions) != 72000:
        raise ValueError(
            "Expected 72,000 Random Forest predictions."
        )

    if combined_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():
        raise ValueError(
            "Duplicate customer-model predictions."
        )

    if combined_folds.duplicated(
        ["model", "fold"]
    ).any():
        raise ValueError(
            "Duplicate model-fold results."
        )

    # --------------------------------------------------
    # Export aggregate results
    # --------------------------------------------------

    comparison.to_csv(
        TABLE_DIR
        / "random_forest_baseline_comparison.csv",
        index=False,
    )

    combined_folds.to_csv(
        TABLE_DIR
        / "random_forest_baseline_all_fold_metrics.csv",
        index=False,
    )

    baseline_comparison.to_csv(
        TABLE_DIR
        / "random_forest_vs_statistical_baselines.csv",
        index=False,
    )

    paired_comparison.to_csv(
        TABLE_DIR
        / "random_forest_vs_logistic_paired.csv",
        index=False,
    )

    combined_predictions.to_csv(
        PREDICTION_DIR
        / "random_forest_baseline_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # Display discrimination and overfitting diagnostics
    # --------------------------------------------------

    print("\n=== RANDOM FOREST FEATURE RANKING ===")

    print(
        comparison[
            [
                "rank",
                "specification",
                "mean_training_roc_auc",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_average_precision",
                "mean_generalisation_gap",
                "mean_brier_score",
                "mean_log_loss",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== CLASSIFICATION PERFORMANCE ===")

    print(
        comparison[
            [
                "specification",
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

    print("\n=== TREE COMPLEXITY AND COMPUTATION ===")

    print(
        comparison[
            [
                "specification",
                "mean_encoded_features",
                "trees_per_fold",
                "mean_tree_depth",
                "mean_tree_leaves",
                "mean_fit_seconds",
                "total_fit_seconds",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== PROBABILITY QUALITY ===")

    print(
        comparison[
            [
                "specification",
                "observed_default_rate",
                "mean_predicted_probability",
                "calibration_gap",
                "pooled_brier_score",
                "pooled_expected_calibration_error",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== COMPARISON WITH STATISTICAL BASELINES ===")

    print(
        baseline_comparison[
            [
                "specification",
                "mean_roc_auc",
                "roc_auc_difference_vs_best_logistic",
                "roc_auc_difference_vs_unweighted_logistic",
                "ap_difference_vs_unweighted_logistic",
                "pooled_brier_skill_score",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PAIRED FOLD COMPARISON WITH LOGISTIC ===")

    print(
        paired_comparison.loc[
            paired_comparison["metric"].isin([
                "roc_auc",
                "average_precision",
                "brier_score",
                "log_loss",
            ]),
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

    print("\n=== POOLED CONFUSION MATRICES ===")

    print(
        comparison[
            [
                "specification",
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            ]
        ].to_string(index=False)
    )

    leader = comparison.iloc[0]

    print("\n=== LEADING RANDOM FOREST SPECIFICATION ===")
    print(f"Model: {leader['model']}")
    print(f"Specification: {leader['specification']}")
    print(f"Mean ROC-AUC: {leader['mean_roc_auc']:.6f}")
    print(
        f"Mean average precision: "
        f"{leader['mean_average_precision']:.6f}"
    )
    print(
        f"Mean generalisation gap: "
        f"{leader['mean_generalisation_gap']:.6f}"
    )
    print(
        f"Mean Brier score: "
        f"{leader['mean_brier_score']:.6f}"
    )

    elapsed = time.perf_counter() - start

    print("\n=== RANDOM FOREST BASELINE SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Specifications evaluated: 3")
    print("Models fitted: 15")
    print("Trees fitted across all models: 4,500")
    print("Out-of-fold predictions: 72,000")
    print("Validation coverage per model: 100%")
    print("Prediction alignment: PASSED")
    print("Pooled metric reconciliation: PASSED")
    print("Tree diagnostics: VERIFIED")
    print("Aggregate CSV tables generated: 16")
    print("Configuration JSON files generated: 3")
    print("Prediction CSV files generated: 4")
    print("Protected test records used for modelling: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Random Forest baseline: PASSED")


if __name__ == "__main__":
    main()
