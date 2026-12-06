
"""Cross-validated XGBoost baselines for credit risk prediction."""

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

from src.visualise_baselines import (
    verify_prediction_integrity,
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

XGB_PARAMETERS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "gamma": 0.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.0,
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": 4,
    "verbosity": 0,
}


# --------------------------------------------------
# Result verification
# --------------------------------------------------


def verify_xgboost_result(
    result: ModelCVResult,
    y,
    audit,
    folds,
):
    """Verify XGBoost predictions and training diagnostics."""

    if result.model_family != "xgboost":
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

    expected_rounds = XGB_PARAMETERS[
        "n_estimators"
    ]

    if not result.fold_metrics[
        "boosting_rounds"
    ].eq(expected_rounds).all():

        raise ValueError(
            "Unexpected number of boosting rounds."
        )

    diagnostic_columns = [
        "boosting_rounds",
        "training_roc_auc",
        "roc_auc_generalisation_gap",
        "fit_seconds",
        "prediction_seconds",
    ]

    if not np.isfinite(
        result.fold_metrics[diagnostic_columns]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid XGBoost diagnostics."
        )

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
            "Incomplete calibration coverage."
        )


# --------------------------------------------------
# Individual model exports
# --------------------------------------------------
def make_json_safe(value):
    """Convert estimator parameters into JSON-compatible values."""

    if isinstance(value, dict):

        return {
            key: make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, float):

        if np.isnan(value):
            return "NaN"

        if np.isposinf(value):
            return "Infinity"

        if np.isneginf(value):
            return "-Infinity"

    return value

def export_xgboost_result(
    result: ModelCVResult,
):
    """Export metrics, predictions and model configuration."""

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
            make_json_safe(result.configuration),
            indent=4,
            default=str,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


# --------------------------------------------------
# Feature specification comparison
# --------------------------------------------------


def create_xgboost_comparison(
    results: list[ModelCVResult],
) -> pd.DataFrame:
    """Rank XGBoost feature configurations."""

    if len(results) != len(SPECIFICATIONS):

        raise ValueError(
            "Incomplete XGBoost comparison."
        )

    records = []

    for result in results:

        row = summarise_model_result(
            result
        )

        row["boosting_rounds"] = int(
            result.fold_metrics[
                "boosting_rounds"
            ].iloc[0]
        )

        row["max_depth"] = XGB_PARAMETERS[
            "max_depth"
        ]

        row["learning_rate"] = XGB_PARAMETERS[
            "learning_rate"
        ]

        row["scale_pos_weight"] = XGB_PARAMETERS[
            "scale_pos_weight"
        ]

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


# --------------------------------------------------
# Comparison with existing model families
# --------------------------------------------------


def compare_with_existing_models(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """Compare XGBoost with logistic and Random Forest."""

    baseline_path = (
        TABLE_DIR / "baseline_leaderboard.csv"
    )

    forest_path = (
        TABLE_DIR / "random_forest_baseline_comparison.csv"
    )

    for path in [baseline_path, forest_path]:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required baseline output missing: {path}"
            )

    baseline = pd.read_csv(
        baseline_path
    )

    forest = pd.read_csv(
        forest_path
    )

    if len(baseline) != 7 or len(forest) != 3:

        raise ValueError(
            "Unexpected existing baseline dimensions."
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

    best_forest = forest.sort_values(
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
            "best_random_forest_model": (
                best_forest["model"]
            ),
            "roc_auc_difference_vs_best_random_forest": (
                row["mean_roc_auc"]
                - best_forest["mean_roc_auc"]
            ),
            "pooled_brier_skill_score": (
                1
                - row["pooled_brier_score"]
                / dummy["pooled_brier_score"]
            ),
        })

    return pd.DataFrame(records)


def create_paired_baseline_comparison(
    results: list[ModelCVResult],
) -> pd.DataFrame:
    """Compare equivalent feature sets using paired folds."""

    logistic_folds = pd.read_csv(
        TABLE_DIR / "baseline_all_fold_metrics.csv"
    )

    forest_folds = pd.read_csv(
        TABLE_DIR
        / "random_forest_baseline_all_fold_metrics.csv"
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

        candidate = (
            result.fold_metrics
            .set_index("fold")
            .sort_index()
        )

        references = [
            (
                "logistic",
                logistic_folds,
                f"logistic_{result.specification}_unweighted",
            ),
            (
                "random_forest",
                forest_folds,
                f"random_forest_{result.specification}_baseline",
            ),
        ]

        for family, frame, model in references:

            reference = (
                frame.loc[
                    frame["model"].eq(model)
                ]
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
                    "reference": model,
                    "reference_family": family,
                    "specification": result.specification,
                    "metric": metric,
                    "xgboost_mean": float(
                        candidate[metric].mean()
                    ),
                    "reference_mean": float(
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
# Main XGBoost experiment
# --------------------------------------------------


def main():
    """Train and evaluate three XGBoost baselines."""

    start = time.perf_counter()

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    verify_prediction_integrity()

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    print("\n=== XGBOOST BASELINE ===")

    print(f"Development records: {len(X):,}")

    print(f"Validation folds: {len(folds)}")

    print(
        f"Feature specifications: "
        f"{len(SPECIFICATIONS)}"
    )

    print("\n=== XGBOOST PARAMETERS ===")

    for parameter, value in XGB_PARAMETERS.items():

        print(f"{parameter}: {value}")

    results = []

    for specification in SPECIFICATIONS:

        model_name = (
            f"xgboost_{specification}_baseline"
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
            model_family="xgboost",
            specification=specification,
            model_name=model_name,
            parameters=XGB_PARAMETERS,
            verbose=True,
        )

        verify_xgboost_result(
            result,
            y,
            audit,
            folds,
        )

        export_xgboost_result(result)

        results.append(result)

        summary = summarise_model_result(
            result
        )

        for metric in [
            "mean_training_roc_auc",
            "mean_roc_auc",
            "mean_generalisation_gap",
            "mean_average_precision",
            "mean_brier_score",
        ]:

            print(
                f"{metric}: "
                f"{summary[metric]:.6f}"
            )

    # --------------------------------------------------
    # Aggregate results
    # --------------------------------------------------

    comparison = create_xgboost_comparison(
        results
    )

    existing_comparison = (
        compare_with_existing_models(
            comparison
        )
    )

    paired_comparison = (
        create_paired_baseline_comparison(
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
            "Expected 15 model-fold results."
        )

    if len(combined_predictions) != 72000:

        raise ValueError(
            "Expected 72,000 predictions."
        )

    if len(paired_comparison) != 42:

        raise ValueError(
            "Unexpected paired comparison count."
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
        / "xgboost_baseline_comparison.csv",
        index=False,
    )

    combined_folds.to_csv(
        TABLE_DIR
        / "xgboost_baseline_all_fold_metrics.csv",
        index=False,
    )

    existing_comparison.to_csv(
        TABLE_DIR
        / "xgboost_vs_existing_baselines.csv",
        index=False,
    )

    paired_comparison.to_csv(
        TABLE_DIR
        / "xgboost_vs_baselines_paired.csv",
        index=False,
    )

    combined_predictions.to_csv(
        PREDICTION_DIR
        / "xgboost_baseline_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # Performance reporting
    # --------------------------------------------------

    print("\n=== XGBOOST FEATURE RANKING ===")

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

    print("\n=== BOOSTING COMPLEXITY AND COMPUTATION ===")

    print(
        comparison[
            [
                "specification",
                "mean_encoded_features",
                "boosting_rounds",
                "max_depth",
                "learning_rate",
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

    print("\n=== COMPARISON WITH EXISTING BASELINES ===")

    print(
        existing_comparison[
            [
                "specification",
                "mean_roc_auc",
                "roc_auc_difference_vs_best_logistic",
                "roc_auc_difference_vs_unweighted_logistic",
                "roc_auc_difference_vs_best_random_forest",
                "ap_difference_vs_unweighted_logistic",
                "pooled_brier_skill_score",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PAIRED FOLD COMPARISONS ===")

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
                "reference_family",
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

    print("\n=== LEADING XGBOOST SPECIFICATION ===")

    print(f"Model: {leader['model']}")

    print(
        f"Specification: "
        f"{leader['specification']}"
    )

    print(
        f"Mean ROC-AUC: "
        f"{leader['mean_roc_auc']:.6f}"
    )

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

    print("\n=== XGBOOST BASELINE SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Statistical baseline integrity: PASSED")
    print("Specifications evaluated: 3")
    print("Models fitted: 15")
    print("Total boosting rounds across models: 4,500")
    print("Out-of-fold predictions: 72,000")
    print("Validation coverage per model: 100%")
    print("Prediction alignment: PASSED")
    print("Pooled metric reconciliation: PASSED")
    print("Boosting diagnostics: VERIFIED")
    print("Paired comparison records: 42")
    print("Aggregate CSV tables generated: 16")
    print("Configuration JSON files generated: 3")
    print("Prediction CSV files generated: 4")
    print("Protected test records used for modelling: 0")

    print(
        f"Total runtime: "
        f"{elapsed:.2f} seconds"
    )

    print("XGBoost baseline: PASSED")


if __name__ == "__main__":
    main()
