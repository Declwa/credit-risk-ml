
"""Nested cross-fitted calibration for shortlisted credit risk models."""

import json
import time
import warnings

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    N_CV_SPLITS,
)

from src.preprocessing import (
    build_model_pipeline,
)

from src.model_training import (
    create_estimator,
    extract_positive_probabilities,
    calculate_positive_class_weight,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.calibration_cv import (
    INNER_SPLITS,
    load_frozen_nested_folds,
    validate_nested_folds,
)

from src.calibration import (
    CALIBRATION_METHODS,
    validate_probabilities,
    fit_calibration_methods,
    apply_calibration_methods,
    calculate_calibration_diagnostics,
)

from src.compare_features import (
    verify_prediction_alignment,
)

from src.evaluation import (
    DEFAULT_THRESHOLD,
    evaluate_probabilities,
    create_calibration_table,
    summarise_fold_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

CANDIDATE_MANIFEST_PATH = (
    TABLE_DIR / "provisional_candidate_manifest.json"
)


# --------------------------------------------------
# Result container
# --------------------------------------------------


@dataclass
class CalibrationCVResult:

    model_name: str

    model_family: str

    specification: str

    fold_metrics: pd.DataFrame

    fold_summary: pd.DataFrame

    oof_predictions: pd.DataFrame

    pooled_metrics: pd.DataFrame

    calibration_tables: pd.DataFrame

    fit_diagnostics: pd.DataFrame

    calibrator_metadata: list

    base_model_fits: int

    calibrator_fits: int


# --------------------------------------------------
# Candidate configuration loading
# --------------------------------------------------


def load_candidate_configurations():
    """Load the frozen provisional model shortlist."""

    manifest = json.loads(
        CANDIDATE_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if manifest["unique_candidates"] != 10:

        raise ValueError(
            "Unexpected candidate count."
        )

    if manifest["final_model_selected"]:

        raise ValueError(
            "Expected provisional model configurations."
        )

    if manifest["protected_test_records_used"] != 0:

        raise ValueError(
            "Unexpected protected test usage."
        )

    candidates = manifest["candidates"]

    names = [
        candidate["model"]
        for candidate in candidates
    ]

    if len(names) != 10:

        raise ValueError(
            "Incomplete candidate coverage."
        )

    if len(set(names)) != len(names):

        raise ValueError(
            "Duplicate candidate model identifiers."
        )

    for candidate in candidates:

        if candidate["family"] not in [
            "logistic",
            "random_forest",
            "xgboost",
        ]:

            raise ValueError(
                "Unsupported candidate model family."
            )

        if candidate["class_weight"] not in [
            "none",
            "balanced",
        ]:

            raise ValueError(
                "Unsupported candidate weighting."
            )

        if candidate["specification"] not in [
            "raw",
            "reduced",
            "expanded",
        ]:

            raise ValueError(
                "Unsupported feature specification."
            )

        if "requested_parameters" not in (
            candidate["configuration"]
        ):

            raise ValueError(
                "Missing candidate training parameters."
            )

    return candidates


# --------------------------------------------------
# Fold-specific parameter resolution
# --------------------------------------------------


def resolve_candidate_parameters(
    candidate,
    y_train,
):
    """Resolve estimator settings using training outcomes only."""

    parameters = dict(
        candidate["configuration"][
            "requested_parameters"
        ]
    )

    family = candidate["family"]

    weighting = candidate["class_weight"]

    if family in [
        "logistic",
        "random_forest",
    ]:

        parameters["class_weight"] = (
            "balanced"
            if weighting == "balanced"
            else None
        )

    elif family == "xgboost":

        parameters["scale_pos_weight"] = (
            calculate_positive_class_weight(
                y_train
            )
            if weighting == "balanced"
            else 1.0
        )

    else:

        raise ValueError(
            "Unsupported candidate model family."
        )

    return parameters


def fit_candidate_model(
    candidate,
    X_train,
    y_train,
):
    """Fit one candidate pipeline on an authorised training subset."""

    parameters = resolve_candidate_parameters(
        candidate,
        y_train,
    )

    estimator = create_estimator(
        candidate["family"],
        parameters,
    )

    pipeline = build_model_pipeline(
        estimator=estimator,
        specification=candidate["specification"],
        model_family=candidate["family"],
    )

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

    fit_seconds = (
        time.perf_counter() - start
    )

    return pipeline, parameters, fit_seconds


# --------------------------------------------------
# Inner cross-fitted probabilities
# --------------------------------------------------


def generate_inner_oof_predictions(
    candidate,
    X,
    y,
    outer_train,
    inner_folds,
    outer_number,
):
    """Generate calibration scores using only outer training data."""

    probabilities = np.full(
        len(X),
        np.nan,
        dtype=float,
    )

    coverage = np.zeros(
        len(X),
        dtype=int,
    )

    diagnostics = []

    allowed = set(outer_train)

    if len(inner_folds) != INNER_SPLITS:

        raise ValueError(
            "Incorrect inner fold count."
        )

    for inner_number, (
        train_idx,
        validation_idx,
    ) in enumerate(inner_folds, start=1):

        if set(train_idx) & set(validation_idx):

            raise ValueError(
                "Inner training-validation overlap."
            )

        if set(train_idx) | set(validation_idx) != allowed:

            raise ValueError(
                "Inner fold exceeds authorised training data."
            )

        pipeline, parameters, fit_seconds = (
            fit_candidate_model(
                candidate,
                X.iloc[train_idx],
                y.iloc[train_idx],
            )
        )

        predicted = extract_positive_probabilities(
            pipeline,
            X.iloc[validation_idx],
        )

        probabilities[validation_idx] = predicted

        coverage[validation_idx] += 1

        metrics = evaluate_probabilities(
            y.iloc[validation_idx],
            predicted,
        )

        diagnostics.append({
            "model": candidate["model"],
            "outer_fold": outer_number,
            "inner_fold": inner_number,
            "fit_type": "inner",
            "training_records": len(train_idx),
            "validation_records": len(validation_idx),
            "training_defaults": int(
                y.iloc[train_idx].sum()
            ),
            "validation_defaults": int(
                y.iloc[validation_idx].sum()
            ),
            "fit_seconds": fit_seconds,
            "roc_auc": metrics["roc_auc"],
            "brier_score": metrics["brier_score"],
            "scale_pos_weight": parameters.get(
                "scale_pos_weight",
                np.nan,
            ),
        })

    if not np.all(
        coverage[outer_train] == 1
    ):

        raise ValueError(
            "Incomplete inner prediction coverage."
        )

    outside = np.ones(
        len(X),
        dtype=bool,
    )

    outside[outer_train] = False

    if coverage[outside].any():

        raise ValueError(
            "Predictions generated outside outer training data."
        )

    if not np.isnan(
        probabilities[outside]
    ).all():

        raise ValueError(
            "Outer validation prediction contamination."
        )

    inner_probabilities = validate_probabilities(
        probabilities[outer_train]
    )

    return (
        inner_probabilities,
        pd.DataFrame(diagnostics),
    )


# --------------------------------------------------
# Calibration result prediction frame
# --------------------------------------------------


def create_calibrated_prediction_frame(
    candidate,
    method,
    probabilities,
    original_probabilities,
    fold_assignments,
    y,
    audit,
):
    """Create aligned out-of-fold calibration predictions."""

    probabilities = validate_probabilities(
        probabilities
    )

    original_probabilities = validate_probabilities(
        original_probabilities
    )

    if len(probabilities) != len(y):

        raise ValueError(
            "Incorrect calibrated prediction count."
        )

    if len(original_probabilities) != len(y):

        raise ValueError(
            "Incorrect original prediction count."
        )

    model_name = (
        f"{candidate['model']}__{method}"
    )

    return pd.DataFrame({
        ID_COLUMN: audit[ID_COLUMN].to_numpy(),
        "profile_group": audit[
            "profile_group"
        ].to_numpy(),
        "validation_fold": fold_assignments,
        TARGET: y.to_numpy(),
        "predicted_probability": probabilities,
        "predicted_class": (
            probabilities >= DEFAULT_THRESHOLD
        ).astype(int),
        "model": model_name,
        "base_model": candidate["model"],
        "calibration_method": method,
        "original_probability": original_probabilities,
    })


# --------------------------------------------------
# Nested cross-fitted calibration
# --------------------------------------------------


def run_nested_calibration_cv(
    candidate,
    X,
    y,
    groups,
    audit,
    outer_folds,
    nested_folds,
    verbose=True,
):
    """Evaluate calibration methods using nested cross-fitting."""

    validate_nested_folds(
        nested_folds,
        outer_folds,
        y,
        groups,
    )

    n = len(X)

    predictions = {
        method: np.full(
            n,
            np.nan,
            dtype=float,
        )
        for method in CALIBRATION_METHODS
    }

    assignments = np.zeros(
        n,
        dtype=int,
    )

    coverage = np.zeros(
        n,
        dtype=int,
    )

    fold_records = []

    fit_frames = []

    metadata_records = []

    base_model_fits = 0

    calibrator_fits = 0

    for outer_number, (
        outer_train,
        outer_validation,
    ) in enumerate(outer_folds, start=1):

        outer_start = time.perf_counter()

        # 1. Generate independent inner OOF scores.

        inner_probabilities, inner_diagnostics = (
            generate_inner_oof_predictions(
                candidate,
                X,
                y,
                outer_train,
                nested_folds[outer_number],
                outer_number,
            )
        )

        base_model_fits += INNER_SPLITS

        fit_frames.append(
            inner_diagnostics
        )

        # 2. Fit calibration mappings using only
        #    outer training outcomes and inner OOF scores.

        calibrators = fit_calibration_methods(
            y.iloc[outer_train],
            inner_probabilities,
        )

        calibrator_fits += 2

        for method, calibrator in calibrators.items():

            metadata_records.append({
                "model": candidate["model"],
                "outer_fold": outer_number,
                **calibrator.get_calibration_metadata(),
            })

        # 3. Refit the base model on the complete
        #    outer training partition.

        pipeline, parameters, fit_seconds = (
            fit_candidate_model(
                candidate,
                X.iloc[outer_train],
                y.iloc[outer_train],
            )
        )

        base_model_fits += 1

        # 4. Predict the untouched outer validation fold.

        raw_probabilities = extract_positive_probabilities(
            pipeline,
            X.iloc[outer_validation],
        )

        raw_metrics = evaluate_probabilities(
            y.iloc[outer_validation],
            raw_probabilities,
        )

        fit_frames.append(
            pd.DataFrame([{
                "model": candidate["model"],
                "outer_fold": outer_number,
                "inner_fold": 0,
                "fit_type": "outer",
                "training_records": len(outer_train),
                "validation_records": len(
                    outer_validation
                ),
                "training_defaults": int(
                    y.iloc[outer_train].sum()
                ),
                "validation_defaults": int(
                    y.iloc[outer_validation].sum()
                ),
                "fit_seconds": fit_seconds,
                "roc_auc": raw_metrics["roc_auc"],
                "brier_score": raw_metrics["brier_score"],
                "scale_pos_weight": parameters.get(
                    "scale_pos_weight",
                    np.nan,
                ),
            }])
        )

        # 5. Apply all calibration strategies.

        calibrated = apply_calibration_methods(
            calibrators,
            raw_probabilities,
        )

        for method, probabilities in calibrated.items():

            predictions[method][
                outer_validation
            ] = probabilities

            metrics = evaluate_probabilities(
                y.iloc[outer_validation],
                probabilities,
            )

            reliability = calculate_calibration_diagnostics(
                y.iloc[outer_validation],
                probabilities,
            )

            fold_records.append({
                "model": (
                    f"{candidate['model']}__{method}"
                ),
                "base_model": candidate["model"],
                "model_family": candidate["family"],
                "specification": candidate["specification"],
                "class_weight": candidate["class_weight"],
                "calibration_method": method,
                "fold": outer_number,
                "training_records": len(outer_train),
                "validation_records": len(
                    outer_validation
                ),
                **metrics,
                **reliability,
            })

        assignments[
            outer_validation
        ] = outer_number

        coverage[
            outer_validation
        ] += 1

        if verbose:

            sigmoid_metrics = evaluate_probabilities(
                y.iloc[outer_validation],
                calibrated["sigmoid"],
            )

            isotonic_metrics = evaluate_probabilities(
                y.iloc[outer_validation],
                calibrated["isotonic"],
            )

            elapsed = (
                time.perf_counter() - outer_start
            )

            print(
                f"Outer fold {outer_number}: "
                f"Raw Brier={raw_metrics['brier_score']:.6f} | "
                f"Sigmoid={sigmoid_metrics['brier_score']:.6f} | "
                f"Isotonic={isotonic_metrics['brier_score']:.6f} | "
                f"Runtime={elapsed:.2f}s",
                flush=True,
            )

    if not np.all(coverage == 1):

        raise ValueError(
            "Incomplete outer validation coverage."
        )

    # --------------------------------------------------
    # Consolidate independent calibration predictions
    # --------------------------------------------------

    prediction_frames = []

    pooled_records = []

    calibration_frames = []

    summary_frames = []

    fold_metrics = pd.DataFrame(
        fold_records
    )

    for method in CALIBRATION_METHODS:

        probabilities = validate_probabilities(
            predictions[method]
        )

        model_name = (
            f"{candidate['model']}__{method}"
        )

        frame = create_calibrated_prediction_frame(
            candidate,
            method,
            probabilities,
            predictions["uncalibrated"],
            assignments,
            y,
            audit,
        )

        verify_prediction_alignment(
            frame,
            y,
            audit,
            outer_folds,
        )

        prediction_frames.append(
            frame
        )

        pooled = evaluate_probabilities(
            y,
            probabilities,
        )

        reliability = calculate_calibration_diagnostics(
            y,
            probabilities,
        )

        pooled_records.append({
            "model": model_name,
            "base_model": candidate["model"],
            "model_family": candidate["family"],
            "specification": candidate["specification"],
            "class_weight": candidate["class_weight"],
            "calibration_method": method,
            **pooled,
            **reliability,
        })

        table = create_calibration_table(
            y,
            probabilities,
        )

        table.insert(
            0,
            "calibration_method",
            method,
        )

        table.insert(
            0,
            "base_model",
            candidate["model"],
        )

        table.insert(
            0,
            "model",
            model_name,
        )

        calibration_frames.append(
            table
        )

        method_folds = fold_metrics.loc[
            fold_metrics[
                "calibration_method"
            ].eq(method)
        ]

        summary = summarise_fold_metrics(
            method_folds
        )

        summary.insert(
            0,
            "calibration_method",
            method,
        )

        summary.insert(
            0,
            "base_model",
            candidate["model"],
        )

        summary.insert(
            0,
            "model",
            model_name,
        )

        summary_frames.append(
            summary
        )

    combined_predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    fit_diagnostics = pd.concat(
        fit_frames,
        ignore_index=True,
    )

    if combined_predictions.shape != (
        n * len(CALIBRATION_METHODS),
        10,
    ):

        raise ValueError(
            "Incorrect calibrated prediction dimensions."
        )

    if combined_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError(
            "Duplicate calibrated predictions."
        )

    if combined_predictions.isna().any().any():

        raise ValueError(
            "Missing calibrated predictions."
        )

    if base_model_fits != (
        N_CV_SPLITS * (INNER_SPLITS + 1)
    ):

        raise ValueError(
            "Incorrect base model fit count."
        )

    if calibrator_fits != (
        N_CV_SPLITS * 2
    ):

        raise ValueError(
            "Incorrect calibrator fit count."
        )

    return CalibrationCVResult(
        model_name=candidate["model"],
        model_family=candidate["family"],
        specification=candidate["specification"],
        fold_metrics=fold_metrics,
        fold_summary=pd.concat(
            summary_frames,
            ignore_index=True,
        ),
        oof_predictions=combined_predictions,
        pooled_metrics=pd.DataFrame(
            pooled_records
        ),
        calibration_tables=pd.concat(
            calibration_frames,
            ignore_index=True,
        ),
        fit_diagnostics=fit_diagnostics,
        calibrator_metadata=metadata_records,
        base_model_fits=base_model_fits,
        calibrator_fits=calibrator_fits,
    )


# --------------------------------------------------
# Reproduce original base model predictions
# --------------------------------------------------


def verify_uncalibrated_reference(
    result,
    reference_predictions,
):
    """Verify regenerated outer predictions against Stage 6."""

    original = (
        result.oof_predictions.loc[
            result.oof_predictions[
                "calibration_method"
            ].eq("uncalibrated")
        ]
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    reference = (
        reference_predictions.loc[
            reference_predictions["model"].eq(
                result.model_name
            )
        ]
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    if len(original) != len(reference):

        raise ValueError(
            "Reference prediction coverage differs."
        )

    for column in [
        ID_COLUMN,
        "profile_group",
        TARGET,
        "validation_fold",
    ]:

        np.testing.assert_array_equal(
            original[column].to_numpy(),
            reference[column].to_numpy(),
        )

    np.testing.assert_allclose(
        original["predicted_probability"],
        reference["predicted_probability"],
        rtol=1e-6,
        atol=1e-8,
        err_msg=(
            f"Original model predictions not reproduced: "
            f"{result.model_name}"
        ),
    )

    return True


# --------------------------------------------------
# Framework smoke test
# --------------------------------------------------


def main():

    start = time.perf_counter()

    print("\n=== NESTED CALIBRATION TRAINING FRAMEWORK ===")

    candidates = load_candidate_configurations()

    X, y, groups, audit = load_modelling_data()

    outer_folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    nested_folds = load_frozen_nested_folds(
        X,
        y,
        groups,
        audit,
        outer_folds,
    )

    candidate = next(
        item
        for item in candidates
        if item["model"]
        == "logistic_expanded_balanced_c_0p01"
    )

    print(f"Candidate: {candidate['model']}")

    print(f"Development records: {len(X):,}")

    print(f"Outer folds: {len(outer_folds)}")

    print(f"Inner folds per outer fold: {INNER_SPLITS}")

    result = run_nested_calibration_cv(
        candidate,
        X,
        y,
        groups,
        audit,
        outer_folds,
        nested_folds,
        verbose=True,
    )

    reference_predictions = pd.read_csv(
        PROJECT_ROOT
        / "data/processed/predictions"
        / "shortlist_predictions_long.csv",
        dtype={"profile_group": "uint64"},
    )

    verify_uncalibrated_reference(
        result,
        reference_predictions,
    )

    print("\nOriginal model reproduction: PASSED")

    print("\n=== NESTED CALIBRATION SMOKE TEST RESULTS ===")

    print(
        result.pooled_metrics[
            [
                "calibration_method",
                "roc_auc",
                "average_precision",
                "brier_score",
                "log_loss",
                "expected_calibration_error",
                "calibration_in_the_large",
                "calibration_slope",
                "mean_predicted_probability",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== SIGMOID CALIBRATOR PARAMETERS ===")

    metadata = pd.DataFrame(
        result.calibrator_metadata
    )

    print(
        metadata.loc[
            metadata["method"].eq("sigmoid"),
            [
                "outer_fold",
                "training_records",
                "intercept",
                "slope",
                "fit_status",
            ]
        ].round(6).to_string(index=False)
    )

    elapsed = time.perf_counter() - start

    print("\n=== NESTED TRAINING FRAMEWORK SUMMARY ===")

    print("Partition integrity: PASSED")
    print("Calibration CV integrity: PASSED")
    print("Candidate configurations loaded: 10")
    print("Smoke-test candidates evaluated: 1")

    print(
        f"Base model fits: "
        f"{result.base_model_fits}"
    )

    print(
        f"Calibrator fits: "
        f"{result.calibrator_fits}"
    )

    print(
        f"Calibration prediction records: "
        f"{len(result.oof_predictions):,}"
    )

    print(
        f"Model-method-fold records: "
        f"{len(result.fold_metrics)}"
    )

    print("Validation coverage: 100%")
    print("Original model reproduction: PASSED")
    print("Prediction alignment: PASSED")
    print("Missing predictions: 0")
    print("Duplicate customer-model predictions: 0")
    print("Formal experiment outputs saved: 0")
    print("Protected test records used for modelling: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Nested calibration training framework: PASSED")


if __name__ == "__main__":
    main()
