
"""Reusable probability calibration and reliability diagnostics."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scipy.optimize import brentq
from scipy.special import expit, logit

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from src.evaluation import (
    evaluate_probabilities,
    create_calibration_table,
)

from src.feature_config import RANDOM_STATE


CALIBRATION_METHODS = [
    "uncalibrated",
    "sigmoid",
    "isotonic",
]

PROBABILITY_EPSILON = 1e-6


# --------------------------------------------------
# Input validation
# --------------------------------------------------


def validate_probabilities(probabilities):
    """Validate a one-dimensional probability vector."""

    values = np.asarray(
        probabilities,
        dtype=float,
    )

    if values.ndim != 1:
        raise ValueError(
            "Probabilities must be one-dimensional."
        )

    if len(values) == 0:
        raise ValueError(
            "Probability vector is empty."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Probabilities contain non-finite values."
        )

    if ((values < 0) | (values > 1)).any():
        raise ValueError(
            "Probabilities must lie within [0, 1]."
        )

    return values


def validate_calibration_inputs(
    y_true,
    probabilities,
):
    """Validate binary outcomes and corresponding probabilities."""

    probabilities = validate_probabilities(
        probabilities
    )

    y = np.asarray(
        y_true,
        dtype=float,
    )

    if y.ndim != 1:
        raise ValueError(
            "Outcomes must be one-dimensional."
        )

    if len(y) != len(probabilities):
        raise ValueError(
            "Outcome and probability lengths differ."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "Outcomes contain non-finite values."
        )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Both binary outcome classes are required."
        )

    return y.astype(int), probabilities


def probability_logits(
    probabilities,
    epsilon=PROBABILITY_EPSILON,
):
    """Convert valid probabilities to finite log-odds."""

    if not 0 < epsilon < 0.5:
        raise ValueError(
            "Epsilon must lie within (0, 0.5)."
        )

    probabilities = validate_probabilities(
        probabilities
    )

    clipped = np.clip(
        probabilities,
        epsilon,
        1 - epsilon,
    )

    return logit(clipped)


# --------------------------------------------------
# Reusable calibration estimator
# --------------------------------------------------


class ProbabilityCalibrator(
    TransformerMixin,
    BaseEstimator,
):
    """Calibrate binary default probability estimates."""

    def __init__(
        self,
        method="sigmoid",
        epsilon=PROBABILITY_EPSILON,
    ):

        self.method = method
        self.epsilon = epsilon

    def fit(
        self,
        X,
        y,
    ):
        """Fit a calibration mapping from probabilities to outcomes."""

        if self.method not in CALIBRATION_METHODS:
            raise ValueError(
                f"Unsupported calibration method: {self.method}"
            )

        if not 0 < self.epsilon < 0.5:
            raise ValueError("Invalid clipping epsilon.")

        y, probabilities = validate_calibration_inputs(
            y,
            X,
        )

        self.n_samples_seen_ = len(y)

        self.observed_default_rate_ = float(
            y.mean()
        )

        self.original_mean_probability_ = float(
            probabilities.mean()
        )

        self.estimator_ = None

        self.fallback_probability_ = None

        self.intercept_ = None

        self.slope_ = None

        self.fit_status_ = "fitted"

        if self.method == "uncalibrated":

            self.fit_status_ = "identity"

        elif np.unique(probabilities).size == 1:

            self.fallback_probability_ = (
                self.observed_default_rate_
            )

            self.fit_status_ = (
                "constant_probability_fallback"
            )

        elif self.method == "sigmoid":

            scores = probability_logits(
                probabilities,
                epsilon=self.epsilon,
            ).reshape(-1, 1)

            estimator = LogisticRegression(
                C=np.inf,
                solver="lbfgs",
                max_iter=3000,
                tol=1e-9,
                class_weight=None,
                random_state=RANDOM_STATE,
            )

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    ConvergenceWarning,
                )

                estimator.fit(
                    scores,
                    y,
                )

            self.intercept_ = float(
                estimator.intercept_[0]
            )

            self.slope_ = float(
                estimator.coef_[0, 0]
            )

            if not np.isfinite([
                self.intercept_,
                self.slope_,
            ]).all():

                raise ValueError(
                    "Non-finite sigmoid coefficients."
                )

            if self.slope_ < 0:

                # A decreasing mapping would reverse
                # the original risk ranking. Use a
                # prevalence-only fallback instead.

                self.fallback_probability_ = (
                    self.observed_default_rate_
                )

                self.fit_status_ = (
                    "negative_slope_fallback"
                )

            else:

                self.estimator_ = estimator

        elif self.method == "isotonic":

            estimator = IsotonicRegression(
                y_min=0.0,
                y_max=1.0,
                increasing=True,
                out_of_bounds="clip",
            )

            estimator.fit(
                probabilities,
                y,
            )

            self.estimator_ = estimator

        self.is_fitted_ = True

        return self

    def transform(
        self,
        X,
    ):
        """Apply a previously fitted calibration mapping."""

        check_is_fitted(
            self,
            "is_fitted_",
        )

        probabilities = validate_probabilities(X)

        if self.method == "uncalibrated":

            calibrated = probabilities.copy()

        elif self.fallback_probability_ is not None:

            calibrated = np.full(
                len(probabilities),
                self.fallback_probability_,
                dtype=float,
            )

        elif self.method == "sigmoid":

            scores = probability_logits(
                probabilities,
                epsilon=self.epsilon,
            ).reshape(-1, 1)

            calibrated = (
                self.estimator_.predict_proba(scores)[:, 1]
            )

        elif self.method == "isotonic":

            calibrated = self.estimator_.predict(
                probabilities
            )

        else:

            raise ValueError(
                "Unsupported fitted calibration method."
            )

        return validate_probabilities(
            calibrated
        )

    def get_calibration_metadata(self):
        """Return serialisable fitted calibration diagnostics."""

        check_is_fitted(
            self,
            "is_fitted_",
        )

        metadata = {
            "method": self.method,
            "epsilon": self.epsilon,
            "training_records": self.n_samples_seen_,
            "training_default_rate": (
                self.observed_default_rate_
            ),
            "training_mean_original_probability": (
                self.original_mean_probability_
            ),
            "fit_status": self.fit_status_,
            "intercept": self.intercept_,
            "slope": self.slope_,
            "fallback_probability": (
                self.fallback_probability_
            ),
        }

        if (
            self.method == "isotonic"
            and self.estimator_ is not None
        ):

            metadata["isotonic_knots"] = int(
                len(self.estimator_.X_thresholds_)
            )

            metadata["minimum_training_probability"] = float(
                self.estimator_.X_min_
            )

            metadata["maximum_training_probability"] = float(
                self.estimator_.X_max_
            )

        return metadata


# --------------------------------------------------
# Calibration-in-the-large
# --------------------------------------------------


def calculate_calibration_in_the_large(
    y_true,
    probabilities,
):
    """Estimate the calibration intercept with slope fixed at one."""

    y, probabilities = validate_calibration_inputs(
        y_true,
        probabilities,
    )

    scores = probability_logits(
        probabilities
    )

    observed_rate = float(y.mean())

    def objective(intercept):

        return float(
            expit(scores + intercept).mean()
            - observed_rate
        )

    intercept = brentq(
        objective,
        -100.0,
        100.0,
        xtol=1e-12,
    )

    return float(intercept)


# --------------------------------------------------
# Joint calibration intercept and slope
# --------------------------------------------------


def calculate_calibration_intercept_slope(
    y_true,
    probabilities,
):
    """Fit an unpenalised logistic calibration diagnostic."""

    y, probabilities = validate_calibration_inputs(
        y_true,
        probabilities,
    )

    scores = probability_logits(
        probabilities
    )

    if np.unique(scores).size < 2:

        return {
            "calibration_intercept": np.nan,
            "calibration_slope": np.nan,
            "calibration_fit_status": "constant_scores",
        }

    estimator = LogisticRegression(
        C=np.inf,
        solver="lbfgs",
        max_iter=3000,
        tol=1e-9,
        class_weight=None,
        random_state=RANDOM_STATE,
    )

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning,
            )

            estimator.fit(
                scores.reshape(-1, 1),
                y,
            )

    except ConvergenceWarning:

        return {
            "calibration_intercept": np.nan,
            "calibration_slope": np.nan,
            "calibration_fit_status": (
                "convergence_failure"
            ),
        }

    intercept = float(
        estimator.intercept_[0]
    )

    slope = float(
        estimator.coef_[0, 0]
    )

    if not np.isfinite([
        intercept,
        slope,
    ]).all():

        return {
            "calibration_intercept": np.nan,
            "calibration_slope": np.nan,
            "calibration_fit_status": (
                "nonfinite_coefficients"
            ),
        }

    return {
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "calibration_fit_status": "fitted",
    }


# --------------------------------------------------
# Extended calibration diagnostics
# --------------------------------------------------


def calculate_calibration_diagnostics(
    y_true,
    probabilities,
):
    """Calculate probability quality and reliability diagnostics."""

    y, probabilities = validate_calibration_inputs(
        y_true,
        probabilities,
    )

    metrics = evaluate_probabilities(
        y,
        probabilities,
    )

    calibration_table = create_calibration_table(
        y,
        probabilities,
    )

    maximum_error = float(
        calibration_table[
            "absolute_calibration_gap"
        ].max()
    )

    squared_error = np.average(
        calibration_table[
            "calibration_gap"
        ].to_numpy() ** 2,
        weights=calibration_table[
            "customers"
        ].to_numpy(),
    )

    prevalence = float(y.mean())

    prevalence_brier = (
        prevalence * (1 - prevalence)
    )

    return {
        "records": len(y),
        "defaults": int(y.sum()),
        "roc_auc": metrics["roc_auc"],
        "average_precision": metrics["average_precision"],
        "brier_score": metrics["brier_score"],
        "log_loss": metrics["log_loss"],
        "expected_calibration_error": (
            metrics["expected_calibration_error"]
        ),
        "maximum_calibration_error": maximum_error,
        "root_mean_squared_calibration_error": float(
            np.sqrt(squared_error)
        ),
        "observed_default_rate": prevalence,
        "mean_predicted_probability": float(
            probabilities.mean()
        ),
        "calibration_gap": float(
            probabilities.mean() - prevalence
        ),
        "calibration_in_the_large": (
            calculate_calibration_in_the_large(
                y,
                probabilities,
            )
        ),
        **calculate_calibration_intercept_slope(
            y,
            probabilities,
        ),
        "probability_std": float(
            probabilities.std(ddof=0)
        ),
        "minimum_probability": float(
            probabilities.min()
        ),
        "maximum_probability": float(
            probabilities.max()
        ),
        "unique_probabilities": int(
            np.unique(probabilities).size
        ),
        "zero_probabilities": int(
            (probabilities == 0).sum()
        ),
        "one_probabilities": int(
            (probabilities == 1).sum()
        ),
        "nonempty_calibration_bins": len(
            calibration_table
        ),
        "brier_skill_vs_observed_prevalence": float(
            1 - metrics["brier_score"] / prevalence_brier
        ),
    }


# --------------------------------------------------
# Fit all calibration methods once
# --------------------------------------------------


def fit_calibration_methods(
    y_train,
    probabilities_train,
):
    """Fit all supported calibration strategies."""

    y, probabilities = validate_calibration_inputs(
        y_train,
        probabilities_train,
    )

    calibrators = {}

    for method in CALIBRATION_METHODS:

        calibrator = ProbabilityCalibrator(
            method=method
        )

        calibrator.fit(
            probabilities,
            y,
        )

        calibrators[method] = calibrator

    return calibrators


def apply_calibration_methods(
    calibrators,
    probabilities,
):
    """Apply fitted calibration mappings to independent scores."""

    if set(calibrators) != set(
        CALIBRATION_METHODS
    ):

        raise ValueError(
            "Incomplete calibration method coverage."
        )

    probabilities = validate_probabilities(
        probabilities
    )

    results = {}

    for method in CALIBRATION_METHODS:

        results[method] = calibrators[
            method
        ].transform(probabilities)

    np.testing.assert_array_equal(
        results["uncalibrated"],
        probabilities,
    )

    order = np.argsort(
        probabilities,
        kind="stable",
    )

    for method in [
        "sigmoid",
        "isotonic",
    ]:

        ordered = results[method][order]

        if (np.diff(ordered) < -1e-12).any():

            raise ValueError(
                f"Non-monotonic calibration mapping: {method}"
            )

    return results


# --------------------------------------------------
# Synthetic framework verification
# --------------------------------------------------


def main():

    print("\n=== PROBABILITY CALIBRATION FRAMEWORK ===")

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    n = 20000

    latent = rng.normal(
        loc=-1.5,
        scale=1.2,
        size=n,
    )

    true_probabilities = expit(latent)

    y = rng.binomial(
        1,
        true_probabilities,
    )

    # Introduce known probability distortion:
    # excess predicted risk and extreme log-odds.

    distorted = expit(
        1.4 * latent + 1.2
    )

    # Separate synthetic calibration fitting
    # and evaluation observations.

    calibration_indices = np.arange(12000)

    evaluation_indices = np.arange(
        12000,
        n,
    )

    calibrators = fit_calibration_methods(
        y[calibration_indices],
        distorted[calibration_indices],
    )

    results = apply_calibration_methods(
        calibrators,
        distorted[evaluation_indices],
    )

    records = []

    for method, probabilities in results.items():

        diagnostics = calculate_calibration_diagnostics(
            y[evaluation_indices],
            probabilities,
        )

        records.append({
            "method": method,
            **diagnostics,
        })

    comparison = pd.DataFrame(records)

    print("\n=== SYNTHETIC EXPERIMENT ===")
    print(f"Total observations: {n:,}")
    print("Calibration observations: 12,000")
    print("Independent evaluation observations: 8,000")

    print("\n=== FITTED SIGMOID PARAMETERS ===")

    metadata = calibrators[
        "sigmoid"
    ].get_calibration_metadata()

    print(
        f"Estimated intercept: "
        f"{metadata['intercept']:.6f}"
    )

    print(
        f"Estimated slope: "
        f"{metadata['slope']:.6f}"
    )

    print(
        f"Theoretical inverse intercept: "
        f"{-1.2 / 1.4:.6f}"
    )

    print(
        f"Theoretical inverse slope: "
        f"{1 / 1.4:.6f}"
    )

    print("\n=== CALIBRATION PERFORMANCE ===")

    print(
        comparison[
            [
                "method",
                "roc_auc",
                "brier_score",
                "log_loss",
                "expected_calibration_error",
                "calibration_in_the_large",
                "calibration_intercept",
                "calibration_slope",
                "mean_predicted_probability",
            ]
        ].round(6).to_string(index=False)
    )

    indexed = comparison.set_index("method")

    assert (
        indexed.loc["sigmoid", "brier_score"]
        < indexed.loc["uncalibrated", "brier_score"]
    )

    assert (
        indexed.loc["sigmoid", "log_loss"]
        < indexed.loc["uncalibrated", "log_loss"]
    )

    assert (
        indexed.loc["isotonic", "brier_score"]
        < indexed.loc["uncalibrated", "brier_score"]
    )

    np.testing.assert_allclose(
        indexed.loc["sigmoid", "roc_auc"],
        indexed.loc["uncalibrated", "roc_auc"],
        atol=1e-12,
        rtol=0,
    )

    assert abs(
        metadata["intercept"] - (-1.2 / 1.4)
    ) < 0.15

    assert abs(
        metadata["slope"] - (1 / 1.4)
    ) < 0.10

    boundary = np.array([
        0.0,
        0.000001,
        0.5,
        0.999999,
        1.0,
    ])

    transformed = probability_logits(boundary)

    assert np.isfinite(transformed).all()

    apply_calibration_methods(
        calibrators,
        boundary,
    )

    constant = ProbabilityCalibrator(
        method="sigmoid"
    ).fit(
        np.full(4, 0.5),
        np.array([0, 0, 0, 1]),
    )

    np.testing.assert_allclose(
        constant.transform(
            np.array([0.1, 0.5, 0.9])
        ),
        [0.25, 0.25, 0.25],
    )

    print("\n=== CALIBRATION FRAMEWORK SUMMARY ===")
    print("Supported calibration methods: 3")
    print("Synthetic observations: 20,000")
    print("Independent synthetic evaluation: PASSED")
    print("Sigmoid parameter recovery: PASSED")
    print("Sigmoid probability improvement: PASSED")
    print("Isotonic Brier improvement: PASSED")
    print("Sigmoid discrimination preservation: PASSED")
    print("Monotonic probability mappings: PASSED")
    print("Probability boundary handling: PASSED")
    print("Constant score handling: PASSED")
    print("Project models trained: 0")
    print("Protected test records used: 0")
    print("Probability calibration framework: PASSED")


if __name__ == "__main__":
    main()
