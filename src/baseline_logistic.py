
"""Regularised logistic regression for credit risk prediction."""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    RANDOM_STATE,
    N_CV_SPLITS,
    FeatureSet,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.preprocessing import (
    build_model_pipeline,
    get_transformed_feature_names,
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

DEFAULT_SPECIFICATION = "raw"

DEFAULT_C = 1.0

MAX_ITERATIONS = 3000

MODEL_NAME = "logistic_raw_unweighted"


def build_logistic_model(
    specification: FeatureSet = DEFAULT_SPECIFICATION,
    C: float = DEFAULT_C,
    class_weight=None,
):
    """Construct a regularised logistic regression pipeline."""

    if not np.isfinite(C) or C <= 0:
        raise ValueError(
            "Regularisation parameter C must be positive."
        )

    estimator = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=MAX_ITERATIONS,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
    )

    return build_model_pipeline(
        estimator=estimator,
        specification=specification,
        model_family="logistic",
    )


def run_logistic_cv(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    specification: FeatureSet = DEFAULT_SPECIFICATION,
    C: float = DEFAULT_C,
    class_weight=None,
    model_name: str = MODEL_NAME,
) -> tuple:
    """Train and evaluate logistic regression across frozen folds."""

    if len(folds) != N_CV_SPLITS:
        raise ValueError(
            "Unexpected number of CV folds."
        )

    if not X.index.equals(y.index):
        raise ValueError(
            "Predictors and outcomes are misaligned."
        )

    probabilities = np.full(
        len(y),
        np.nan,
        dtype=float,
    )

    assignments = np.full(
        len(y),
        -1,
        dtype=int,
    )

    validation_counts = np.zeros(
        len(y),
        dtype=int,
    )

    records = []
    coefficient_records = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        pipeline = build_logistic_model(
            specification=specification,
            C=C,
            class_weight=class_weight,
        )

        # ----------------------------------------------
        # Fit preprocessing and model on training data
        # ----------------------------------------------

        start = time.perf_counter()

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning,
            )

            pipeline.fit(
                X_train,
                y_train,
            )

        fit_seconds = time.perf_counter() - start

        model = pipeline.named_steps["model"]

        iterations = int(
            np.max(model.n_iter_)
        )

        # ----------------------------------------------
        # Generate held-out validation probabilities
        # ----------------------------------------------

        start = time.perf_counter()

        positive_index = np.flatnonzero(
            model.classes_ == 1
        )[0]

        fold_probabilities = pipeline.predict_proba(
            X_val
        )[:, positive_index]

        prediction_seconds = (
            time.perf_counter() - start
        )

        if not np.isfinite(
            fold_probabilities
        ).all():
            raise ValueError(
                "Non-finite validation probabilities."
            )

        if validation_counts[val_idx].any():
            raise ValueError(
                "Duplicate validation predictions."
            )

        probabilities[val_idx] = fold_probabilities
        assignments[val_idx] = fold_number
        validation_counts[val_idx] += 1

        # ----------------------------------------------
        # Evaluate validation performance
        # ----------------------------------------------

        metrics = evaluate_probabilities(
            y_val,
            fold_probabilities,
            threshold=DEFAULT_THRESHOLD,
        )

        feature_names = get_transformed_feature_names(
            pipeline
        )

        coefficients = model.coef_.ravel()

        if len(feature_names) != len(coefficients):
            raise ValueError(
                "Coefficient and feature dimensions differ."
            )

        records.append({
            "model": model_name,
            "specification": specification,
            "C": C,
            "class_weight": (
                "none"
                if class_weight is None
                else str(class_weight)
            ),
            "fold": fold_number,
            "training_records": len(train_idx),
            "validation_records": len(val_idx),
            "transformed_features": len(feature_names),
            "training_default_rate": float(
                y_train.mean()
            ),
            "iterations": iterations,
            "converged": True,
            "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds,
            **metrics,
        })

        # ----------------------------------------------
        # Retain fold-level model coefficients
        # ----------------------------------------------

        for feature, coefficient in zip(
            feature_names,
            coefficients,
        ):

            coefficient_records.append({
                "model": model_name,
                "fold": fold_number,
                "feature": feature,
                "coefficient": float(coefficient),
                "absolute_coefficient": float(
                    abs(coefficient)
                ),
            })

        print(
            f"Fold {fold_number}: "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"AP={metrics['average_precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"Brier={metrics['brier_score']:.4f} | "
            f"Iterations={iterations} | "
            f"Fit={fit_seconds:.2f}s"
        )

    if not np.all(validation_counts == 1):
        raise ValueError(
            "Incomplete out-of-fold validation coverage."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid out-of-fold probabilities."
        )

    if not np.isin(
        assignments,
        range(1, N_CV_SPLITS + 1),
    ).all():
        raise ValueError(
            "Invalid fold assignments."
        )

    return (
        pd.DataFrame(records),
        probabilities,
        assignments,
        pd.DataFrame(coefficient_records),
    )


def create_logistic_oof_predictions(
    y: pd.Series,
    audit: pd.DataFrame,
    probabilities: np.ndarray,
    assignments: np.ndarray,
    model_name: str = MODEL_NAME,
) -> pd.DataFrame:
    """Construct aligned out-of-fold probability predictions."""

    if not (
        len(y)
        == len(audit)
        == len(probabilities)
        == len(assignments)
    ):
        raise ValueError(
            "Prediction and outcome lengths differ."
        )

    if not y.index.equals(audit.index):
        raise ValueError(
            "Prediction records are misaligned."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite predicted probabilities."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError(
            "Probabilities outside [0, 1]."
        )

    predictions = pd.DataFrame({
        ID_COLUMN: audit[ID_COLUMN].to_numpy(),
        "profile_group": audit["profile_group"].to_numpy(),
        "validation_fold": assignments,
        TARGET: y.to_numpy(),
        "predicted_probability": probabilities,
        "predicted_class": (
            probabilities >= DEFAULT_THRESHOLD
        ).astype(int),
        "model": model_name,
    })

    if not predictions[ID_COLUMN].is_unique:
        raise ValueError(
            "Duplicate customer-level predictions."
        )

    if predictions.isna().any().any():
        raise ValueError(
            "Missing prediction values."
        )

    return predictions


def summarise_coefficients(
    coefficients: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise regularised coefficients across training folds."""

    summary = (
        coefficients.groupby("feature")
        .agg(
            folds_present=("fold", "nunique"),
            mean_coefficient=("coefficient", "mean"),
            std_coefficient=("coefficient", "std"),
            mean_absolute_coefficient=(
                "absolute_coefficient",
                "mean",
            ),
            minimum_coefficient=("coefficient", "min"),
            maximum_coefficient=("coefficient", "max"),
        )
        .reset_index()
    )

    summary["sign_consistent"] = (
        summary["minimum_coefficient"].gt(0)
        | summary["maximum_coefficient"].lt(0)
    )

    return summary.sort_values(
        "mean_absolute_coefficient",
        ascending=False,
    ).reset_index(drop=True)


def compare_with_dummy(
    fold_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Compare logistic regression with the prior baseline."""

    dummy_path = (
        TABLE_DIR / "dummy_cv_summary.csv"
    )

    if not dummy_path.is_file():
        raise FileNotFoundError(
            "Dummy baseline results are missing."
        )

    dummy = pd.read_csv(dummy_path)

    comparison = fold_summary[
        [
            "metric",
            "preferred_direction",
            "mean",
        ]
    ].rename(
        columns={"mean": "logistic"}
    )

    comparison = comparison.merge(
        dummy[["metric", "mean"]].rename(
            columns={"mean": "dummy"}
        ),
        on="metric",
        how="inner",
        validate="one_to_one",
    )

    if len(comparison) != len(fold_summary):
        raise ValueError(
            "Incomplete baseline metric comparison."
        )

    comparison["absolute_difference"] = (
        comparison["logistic"]
        - comparison["dummy"]
    )

    comparison["improvement"] = np.where(
        comparison["preferred_direction"].eq("higher"),
        comparison["absolute_difference"],
        -comparison["absolute_difference"],
    )

    return comparison


def main() -> None:
    """Execute the reference logistic regression baseline."""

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

    print("\n=== LOGISTIC REGRESSION BASELINE ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Feature specification: {DEFAULT_SPECIFICATION}")
    print(f"Development records: {len(X):,}")
    print(f"Original predictors: {X.shape[1]}")
    print(f"Regularisation C: {DEFAULT_C}")
    print("Regularisation: L2")
    print("Solver: lbfgs")
    print("Class weighting: None")
    print(f"Cross-validation folds: {len(folds)}")
    print(f"Classification threshold: {DEFAULT_THRESHOLD}")

    print("\n=== FOLD PERFORMANCE ===")

    (
        fold_results,
        probabilities,
        assignments,
        coefficients,
    ) = run_logistic_cv(
        X,
        y,
        folds,
        specification=DEFAULT_SPECIFICATION,
        C=DEFAULT_C,
        class_weight=None,
        model_name=MODEL_NAME,
    )

    fold_summary = summarise_fold_metrics(
        fold_results
    )

    fold_summary.insert(
        0,
        "model",
        MODEL_NAME,
    )

    pooled_metrics = evaluate_probabilities(
        y,
        probabilities,
    )

    predictions = create_logistic_oof_predictions(
        y,
        audit,
        probabilities,
        assignments,
    )

    calibration = create_calibration_table(
        y,
        probabilities,
    )

    calibration.insert(
        0,
        "model",
        MODEL_NAME,
    )

    coefficient_summary = summarise_coefficients(
        coefficients
    )

    comparison = compare_with_dummy(
        fold_summary
    )

    # ----------------------------------------------
    # Export aggregate model performance
    # ----------------------------------------------

    fold_results.to_csv(
        TABLE_DIR / "logistic_raw_cv_fold_metrics.csv",
        index=False,
    )

    fold_summary.to_csv(
        TABLE_DIR / "logistic_raw_cv_summary.csv",
        index=False,
    )

    pd.DataFrame([{
        "model": MODEL_NAME,
        **pooled_metrics,
    }]).to_csv(
        TABLE_DIR / "logistic_raw_oof_metrics.csv",
        index=False,
    )

    calibration.to_csv(
        TABLE_DIR / "logistic_raw_calibration.csv",
        index=False,
    )

    coefficients.to_csv(
        TABLE_DIR / "logistic_raw_fold_coefficients.csv",
        index=False,
    )

    coefficient_summary.to_csv(
        TABLE_DIR / "logistic_raw_coefficient_summary.csv",
        index=False,
    )

    comparison.to_csv(
        TABLE_DIR / "logistic_vs_dummy.csv",
        index=False,
    )

    predictions.to_csv(
        PREDICTION_DIR / "logistic_raw_oof_predictions.csv",
        index=False,
    )

    print("\n=== CROSS-VALIDATION METRIC SUMMARY ===")

    print(
        fold_summary[
            [
                "metric",
                "mean",
                "std",
                "minimum",
                "maximum",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== POOLED OUT-OF-FOLD PERFORMANCE ===")

    for metric in [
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
        "observed_default_rate",
        "mean_predicted_probability",
        "calibration_gap",
        "expected_calibration_error",
    ]:
        print(
            f"{metric}: "
            f"{pooled_metrics[metric]:.6f}"
        )

    print("\n=== COMPARISON WITH DUMMY BASELINE ===")

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\n=== POOLED CONFUSION MATRIX ===")

    for metric in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]:
        print(
            f"{metric}: "
            f"{pooled_metrics[metric]:,}"
        )

    print("\n=== TOP 15 COEFFICIENTS BY MAGNITUDE ===")

    print(
        coefficient_summary.head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== CONVERGENCE SUMMARY ===")

    print(
        fold_results[
            [
                "fold",
                "transformed_features",
                "iterations",
                "converged",
                "fit_seconds",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== LOGISTIC BASELINE SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print(f"Models fitted: {len(folds)}")
    print("Convergence failures: 0")
    print(f"Out-of-fold predictions: {len(predictions):,}")
    print("Validation coverage: 100%")
    print("Missing predictions: 0")
    print("Duplicate predictions: 0")
    print("Aggregate tables generated: 7")
    print("Customer-level prediction files generated: 1")
    print("Protected test records used for modelling: 0")
    print("Logistic regression baseline: PASSED")


if __name__ == "__main__":
    main()
