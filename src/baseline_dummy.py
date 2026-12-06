
"""Prior-probability dummy classifier for credit risk benchmarking."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier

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

MODEL_NAME = "dummy_prior"


def run_dummy_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate fold-level metrics and out-of-fold predictions."""

    if len(folds) != N_CV_SPLITS:
        raise ValueError("Unexpected number of CV folds.")

    oof_probabilities = np.full(
        len(y),
        np.nan,
        dtype=float,
    )

    oof_folds = np.full(
        len(y),
        -1,
        dtype=int,
    )

    validation_counts = np.zeros(
        len(y),
        dtype=int,
    )

    records = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = DummyClassifier(
            strategy="prior",
            random_state=RANDOM_STATE,
        )

        start = time.perf_counter()

        model.fit(
            X_train,
            y_train,
        )

        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()

        positive_class_index = np.flatnonzero(
            model.classes_ == 1
        )[0]

        probabilities = model.predict_proba(
            X_val
        )[:, positive_class_index]

        prediction_seconds = (
            time.perf_counter() - start
        )

        training_prevalence = float(
            y_train.mean()
        )

        np.testing.assert_allclose(
            probabilities,
            training_prevalence,
        )

        if validation_counts[val_idx].any():
            raise ValueError(
                "Duplicate out-of-fold predictions."
            )

        oof_probabilities[val_idx] = probabilities
        oof_folds[val_idx] = fold_number
        validation_counts[val_idx] += 1

        metrics = evaluate_probabilities(
            y_val,
            probabilities,
            threshold=DEFAULT_THRESHOLD,
        )

        records.append({
            "model": MODEL_NAME,
            "fold": fold_number,
            "training_records": len(train_idx),
            "validation_records": len(val_idx),
            "training_default_rate": training_prevalence,
            "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds,
            **metrics,
        })

        print(
            f"Fold {fold_number}: "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"AP={metrics['average_precision']:.4f} | "
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"Brier={metrics['brier_score']:.4f}"
        )

    if not np.all(validation_counts == 1):
        raise ValueError(
            "Incomplete out-of-fold validation coverage."
        )

    if not np.isfinite(oof_probabilities).all():
        raise ValueError(
            "Invalid out-of-fold probabilities."
        )

    if not np.isin(
        oof_folds,
        range(1, N_CV_SPLITS + 1),
    ).all():
        raise ValueError(
            "Invalid out-of-fold assignments."
        )

    fold_results = pd.DataFrame(records)

    return fold_results, oof_probabilities, oof_folds


def create_oof_predictions(
    y: pd.Series,
    audit: pd.DataFrame,
    probabilities: np.ndarray,
    fold_assignments: np.ndarray,
) -> pd.DataFrame:
    """Construct aligned customer-level validation predictions."""

    if not (
        len(y)
        == len(audit)
        == len(probabilities)
        == len(fold_assignments)
    ):
        raise ValueError(
            "Out-of-fold prediction lengths differ."
        )

    if not y.index.equals(audit.index):
        raise ValueError(
            "Outcomes and audit records are misaligned."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid predicted probabilities.")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError("Probabilities outside [0, 1].")

    predictions = pd.DataFrame({
        ID_COLUMN: audit[ID_COLUMN].to_numpy(),
        "profile_group": audit["profile_group"].to_numpy(),
        "validation_fold": fold_assignments,
        TARGET: y.to_numpy(),
        "predicted_probability": probabilities,
        "predicted_class": (
            probabilities >= DEFAULT_THRESHOLD
        ).astype(int),
        "model": MODEL_NAME,
    })

    if not predictions[ID_COLUMN].is_unique:
        raise ValueError(
            "Duplicate customer-level predictions."
        )

    if predictions.isna().any().any():
        raise ValueError(
            "Missing out-of-fold prediction values."
        )

    return predictions


def verify_dummy_results(
    fold_results: pd.DataFrame,
    pooled_metrics: dict,
) -> None:
    """Check expected behaviour of the prior-probability baseline."""

    np.testing.assert_allclose(
        fold_results["roc_auc"],
        0.5,
    )

    np.testing.assert_allclose(
        fold_results["average_precision"],
        fold_results["observed_default_rate"],
    )

    np.testing.assert_allclose(
        fold_results["mean_predicted_probability"],
        fold_results["training_default_rate"],
    )

    np.testing.assert_allclose(
        fold_results["balanced_accuracy"],
        0.5,
    )

    assert pooled_metrics["records"] == 24000
    assert pooled_metrics["defaults"] == 5308

    assert pooled_metrics["true_negatives"] == 18692
    assert pooled_metrics["false_negatives"] == 5308

    assert pooled_metrics["true_positives"] == 0
    assert pooled_metrics["false_positives"] == 0

    assert pooled_metrics["recall"] == 0
    assert pooled_metrics["specificity"] == 1

    assert pooled_metrics["accuracy"] == (
        18692 / 24000
    )


def main() -> None:
    """Execute and export the cross-validated dummy baseline."""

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

    print("\n=== DUMMY CLASSIFIER BASELINE ===")
    print(f"Model: {MODEL_NAME}")
    print("Strategy: prior")
    print(f"Development records: {len(X):,}")
    print(f"Cross-validation folds: {len(folds)}")
    print(f"Default prevalence: {y.mean():.6f}")
    print(f"Classification threshold: {DEFAULT_THRESHOLD}")

    print("\n=== FOLD PERFORMANCE ===")

    fold_results, probabilities, assignments = (
        run_dummy_baseline(
            X,
            y,
            folds,
        )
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
        threshold=DEFAULT_THRESHOLD,
    )

    verify_dummy_results(
        fold_results,
        pooled_metrics,
    )

    pooled_results = pd.DataFrame([{
        "model": MODEL_NAME,
        **pooled_metrics,
    }])

    predictions = create_oof_predictions(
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

    # --------------------------------------------------
    # Export aggregate performance results
    # --------------------------------------------------

    fold_results.to_csv(
        TABLE_DIR / "dummy_cv_fold_metrics.csv",
        index=False,
    )

    fold_summary.to_csv(
        TABLE_DIR / "dummy_cv_summary.csv",
        index=False,
    )

    pooled_results.to_csv(
        TABLE_DIR / "dummy_oof_metrics.csv",
        index=False,
    )

    calibration.to_csv(
        TABLE_DIR / "dummy_calibration.csv",
        index=False,
    )

    # Customer-level predictions remain outside version control.

    predictions.to_csv(
        PREDICTION_DIR / "dummy_oof_predictions.csv",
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

    print("\n=== POOLED CONFUSION MATRIX ===")

    print(
        f"True negatives: "
        f"{pooled_metrics['true_negatives']:,}"
    )

    print(
        f"False positives: "
        f"{pooled_metrics['false_positives']:,}"
    )

    print(
        f"False negatives: "
        f"{pooled_metrics['false_negatives']:,}"
    )

    print(
        f"True positives: "
        f"{pooled_metrics['true_positives']:,}"
    )

    print("\n=== CALIBRATION SUMMARY ===")

    print(
        calibration.round(6).to_string(index=False)
    )

    print("\n=== EXPORTED FILES ===")

    for filename in [
        "dummy_cv_fold_metrics.csv",
        "dummy_cv_summary.csv",
        "dummy_oof_metrics.csv",
        "dummy_calibration.csv",
    ]:
        print(
            (TABLE_DIR / filename)
            .relative_to(PROJECT_ROOT)
        )

    print(
        (
            PREDICTION_DIR
            / "dummy_oof_predictions.csv"
        ).relative_to(PROJECT_ROOT)
    )

    print("\n=== DUMMY BASELINE SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print(f"Models fitted: {len(folds)}")
    print(f"Out-of-fold predictions: {len(predictions):,}")
    print("Validation coverage: 100%")
    print("Missing predictions: 0")
    print("Duplicate predictions: 0")
    print("Protected test records used for modelling: 0")
    print("Baseline verification: PASSED")


if __name__ == "__main__":
    main()
