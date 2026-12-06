
"""Reusable statistical evaluation metrics for credit risk models."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_THRESHOLD = 0.5

DEFAULT_CALIBRATION_BINS = 10

PRIMARY_METRIC = "roc_auc"

SECONDARY_METRIC = "average_precision"


METRIC_DIRECTIONS = {
    "roc_auc": "higher",
    "average_precision": "higher",
    "accuracy": "higher",
    "balanced_accuracy": "higher",
    "precision": "higher",
    "recall": "higher",
    "specificity": "higher",
    "f1": "higher",
    "mcc": "higher",
    "brier_score": "lower",
    "log_loss": "lower",
    "expected_calibration_error": "lower",
}


def validate_evaluation_inputs(
    y_true,
    y_probability,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate binary outcomes and predicted probabilities."""

    y = np.asarray(y_true, dtype=float)

    probabilities = np.asarray(
        y_probability,
        dtype=float,
    )

    if y.ndim != 1 or probabilities.ndim != 1:
        raise ValueError(
            "Outcomes and probabilities must be one-dimensional."
        )

    if len(y) == 0:
        raise ValueError("Evaluation inputs are empty.")

    if len(y) != len(probabilities):
        raise ValueError(
            "Outcome and probability lengths differ."
        )

    if not np.isfinite(y).all():
        raise ValueError("Non-finite outcome values.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probability values.")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Outcomes must contain both binary classes."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Predicted probabilities must be between 0 and 1."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Classification threshold must be between 0 and 1."
        )

    return y.astype(int), probabilities


def create_calibration_table(
    y_true,
    y_probability,
    n_bins: int = DEFAULT_CALIBRATION_BINS,
) -> pd.DataFrame:
    """Summarise probability calibration using equal-width bins."""

    y, probabilities = validate_evaluation_inputs(
        y_true,
        y_probability,
    )

    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 2
    ):
        raise ValueError(
            "Number of calibration bins must be an integer >= 2."
        )

    edges = np.linspace(
        0,
        1,
        n_bins + 1,
    )

    assignments = np.searchsorted(
        edges[1:-1],
        probabilities,
        side="right",
    )

    records = []

    for bin_number in range(n_bins):

        mask = assignments == bin_number

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(
            probabilities[mask].mean()
        )

        observed_rate = float(
            y[mask].mean()
        )

        calibration_gap = (
            mean_probability - observed_rate
        )

        records.append({
            "bin": bin_number + 1,
            "lower_bound": edges[bin_number],
            "upper_bound": edges[bin_number + 1],
            "customers": count,
            "defaults": int(y[mask].sum()),
            "population_share": count / len(y),
            "mean_predicted_probability": mean_probability,
            "observed_default_rate": observed_rate,
            "calibration_gap": calibration_gap,
            "absolute_calibration_gap": abs(
                calibration_gap
            ),
        })

    summary = pd.DataFrame(records)

    if summary["customers"].sum() != len(y):
        raise ValueError(
            "Calibration table excluded observations."
        )

    return summary


def calculate_expected_calibration_error(
    y_true,
    y_probability,
    n_bins: int = DEFAULT_CALIBRATION_BINS,
) -> float:
    """Calculate population-weighted absolute calibration error."""

    summary = create_calibration_table(
        y_true,
        y_probability,
        n_bins=n_bins,
    )

    return float(
        (
            summary["population_share"]
            * summary["absolute_calibration_gap"]
        ).sum()
    )


def evaluate_probabilities(
    y_true,
    y_probability,
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = DEFAULT_CALIBRATION_BINS,
) -> dict:
    """Calculate discrimination, classification and probability metrics."""

    y, probabilities = validate_evaluation_inputs(
        y_true,
        y_probability,
        threshold,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = tn / (tn + fp)

    false_positive_rate = fp / (fp + tn)

    false_negative_rate = fn / (fn + tp)

    observed_rate = float(y.mean())

    mean_probability = float(
        probabilities.mean()
    )

    metrics = {
        "records": len(y),
        "defaults": int(y.sum()),
        "threshold": float(threshold),

        # Discrimination
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),

        "average_precision": float(
            average_precision_score(y, probabilities)
        ),

        # Threshold-dependent classification
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),

        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),

        "specificity": float(specificity),

        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),

        "mcc": float(
            matthews_corrcoef(y, predictions)
        ),

        "false_positive_rate": float(
            false_positive_rate
        ),

        "false_negative_rate": float(
            false_negative_rate
        ),

        # Probability quality
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),

        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1],
            )
        ),

        # Calibration
        "observed_default_rate": observed_rate,

        "mean_predicted_probability": mean_probability,

        "calibration_gap": (
            mean_probability - observed_rate
        ),

        "expected_calibration_error": (
            calculate_expected_calibration_error(
                y,
                probabilities,
                n_bins=n_bins,
            )
        ),

        # Confusion matrix
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "predicted_positive_rate": float(
            predictions.mean()
        ),
    }

    if tn + fp + fn + tp != len(y):
        raise ValueError(
            "Confusion matrix does not reconcile."
        )

    if not np.isfinite(
        list(metrics.values())
    ).all():
        raise ValueError(
            "Non-finite evaluation metrics detected."
        )

    return metrics


def summarise_fold_metrics(
    fold_results: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise performance variability across validation folds."""

    if len(fold_results) < 2:
        raise ValueError(
            "At least two validation folds are required."
        )

    records = []

    for metric, direction in METRIC_DIRECTIONS.items():

        if metric not in fold_results.columns:
            raise ValueError(
                f"Required metric missing: {metric}"
            )

        values = fold_results[metric]

        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(
                f"Non-finite fold metric: {metric}"
            )

        records.append({
            "metric": metric,
            "preferred_direction": direction,
            "folds": len(values),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "median": float(values.median()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        })

    return pd.DataFrame(records)


def compare_thresholds(
    y_true,
    y_probability,
    thresholds=None,
) -> pd.DataFrame:
    """Evaluate classification performance at alternative thresholds."""

    if thresholds is None:
        thresholds = np.linspace(
            0.05,
            0.95,
            19,
        )

    records = []

    for threshold in thresholds:

        metrics = evaluate_probabilities(
            y_true,
            y_probability,
            threshold=float(threshold),
        )

        records.append(metrics)

    if not records:
        raise ValueError("No thresholds supplied.")

    return pd.DataFrame(records)


def main() -> None:
    """Verify metric calculations using synthetic predictions."""

    y = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1,
    ])

    scenarios = {
        "perfect": np.array([
            0, 0, 0, 0,
            1, 1, 1, 1,
        ]),

        "constant_probability": np.full(
            len(y),
            0.5,
        ),

        "imperfect": np.array([
            0.10, 0.20, 0.40, 0.70,
            0.30, 0.60, 0.80, 0.90,
        ]),
    }

    records = []

    print("\n=== EVALUATION FRAMEWORK VERIFICATION ===")
    print(f"Synthetic observations: {len(y)}")
    print(f"Primary metric: {PRIMARY_METRIC}")
    print(f"Secondary metric: {SECONDARY_METRIC}")
    print(f"Default threshold: {DEFAULT_THRESHOLD}")

    for name, probabilities in scenarios.items():

        metrics = evaluate_probabilities(
            y,
            probabilities,
        )

        records.append({
            "scenario": name,
            **metrics,
        })

    summary = pd.DataFrame(records)

    columns = [
        "scenario",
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

    print("\n=== SYNTHETIC PERFORMANCE RESULTS ===")

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    perfect = records[0]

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
    ]:
        np.testing.assert_allclose(
            perfect[metric],
            1.0,
        )

    np.testing.assert_allclose(
        perfect["brier_score"],
        0.0,
    )

    constant = records[1]

    np.testing.assert_allclose(
        constant["roc_auc"],
        0.5,
    )

    np.testing.assert_allclose(
        constant["average_precision"],
        0.5,
    )

    np.testing.assert_allclose(
        constant["brier_score"],
        0.25,
    )

    imperfect = records[2]

    assert imperfect["true_negatives"] == 3
    assert imperfect["false_positives"] == 1
    assert imperfect["false_negatives"] == 1
    assert imperfect["true_positives"] == 3

    np.testing.assert_allclose(
        imperfect["accuracy"],
        0.75,
    )

    np.testing.assert_allclose(
        imperfect["mcc"],
        0.5,
    )

    print("\n=== CALIBRATION TABLE ===")

    calibration = create_calibration_table(
        y,
        scenarios["imperfect"],
        n_bins=5,
    )

    print(
        calibration.round(4).to_string(index=False)
    )

    print("\n=== THRESHOLD COMPARISON ===")

    threshold_summary = compare_thresholds(
        y,
        scenarios["imperfect"],
        thresholds=[0.3, 0.5, 0.7],
    )

    print(
        threshold_summary[
            [
                "threshold",
                "precision",
                "recall",
                "specificity",
                "f1",
                "true_positives",
                "false_positives",
            ]
        ].round(4).to_string(index=False)
    )

    fold_results = pd.DataFrame([
        evaluate_probabilities(y, probabilities)
        for probabilities in scenarios.values()
    ])

    fold_summary = summarise_fold_metrics(
        fold_results
    )

    print("\n=== METRIC AGGREGATION VERIFICATION ===")

    print(
        fold_summary.round(4).to_string(index=False)
    )

    print("\n=== EVALUATION FRAMEWORK SUMMARY ===")
    print("Perfect prediction checks: PASSED")
    print("Constant probability checks: PASSED")
    print("Confusion matrix checks: PASSED")
    print("Calibration table checks: PASSED")
    print("Threshold comparison: PASSED")
    print("Metric aggregation: PASSED")
    print("Protected test records accessed: 0")
    print("Models trained: 0")
    print("Evaluation framework: PASSED")


if __name__ == "__main__":
    main()
