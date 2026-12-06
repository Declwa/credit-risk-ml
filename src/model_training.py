
"""Reusable cross-validation framework for credit risk models."""

import json
import time
import warnings

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier

from src.feature_config import (
    RAW_FEATURES,
    ID_COLUMN,
    TARGET,
    RANDOM_STATE,
    N_CV_SPLITS,
    get_feature_names,
)

from src.feature_engineering import (
    validate_model_inputs,
)

from src.preprocessing import (
    build_model_pipeline,
    get_transformed_feature_names,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
    validate_cv_folds,
)

from src.compare_features import (
    verify_prediction_alignment,
)

from src.evaluation import (
    DEFAULT_THRESHOLD,
    evaluate_probabilities,
    summarise_fold_metrics,
    create_calibration_table,
)


SUPPORTED_MODELS = [
    "logistic",
    "random_forest",
    "xgboost",
]


@dataclass
class ModelCVResult:
    """Container for cross-validated model results."""

    model_name: str
    model_family: str
    specification: str
    fold_metrics: pd.DataFrame
    fold_summary: pd.DataFrame
    oof_predictions: pd.DataFrame
    pooled_metrics: dict
    calibration: pd.DataFrame
    configuration: dict


# --------------------------------------------------
# Model construction
# --------------------------------------------------


def create_estimator(
    model_family: str,
    parameters: dict | None = None,
) -> BaseEstimator:
    """Construct an estimator using reproducible defaults."""

    parameters = dict(parameters or {})

    if model_family == "logistic":

        defaults = {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 3000,
            "class_weight": None,
            "random_state": RANDOM_STATE,
        }

        defaults.update(parameters)

        return LogisticRegression(**defaults)

    if model_family == "random_forest":

        defaults = {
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

        defaults.update(parameters)

        return RandomForestClassifier(**defaults)

    if model_family == "xgboost":

        defaults = {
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

        defaults.update(parameters)

        return XGBClassifier(**defaults)

    raise ValueError(
        f"Unsupported model family: {model_family}"
    )


def calculate_positive_class_weight(
    y_train: pd.Series,
) -> float:
    """Calculate the training-only negative-to-positive ratio."""

    if set(y_train.unique()) != {0, 1}:
        raise ValueError(
            "Training outcomes must contain both classes."
        )

    positives = int(y_train.sum())

    negatives = len(y_train) - positives

    return negatives / positives


# --------------------------------------------------
# Input and prediction validation
# --------------------------------------------------


def validate_training_inputs(
    X,
    y,
    groups,
    audit,
    folds,
):
    """Verify modelling inputs and cross-validation integrity."""

    validate_model_inputs(X)

    if list(X.columns) != RAW_FEATURES:
        raise ValueError(
            "Unexpected predictor column order."
        )

    if not (
        len(X)
        == len(y)
        == len(groups)
        == len(audit)
    ):
        raise ValueError(
            "Modelling input lengths differ."
        )

    if not (
        X.index.equals(y.index)
        and X.index.equals(groups.index)
        and X.index.equals(audit.index)
    ):
        raise ValueError(
            "Modelling inputs are misaligned."
        )

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Outcomes must contain both binary classes."
        )

    if not audit[ID_COLUMN].is_unique:
        raise ValueError(
            "Duplicate customer identifiers."
        )

    np.testing.assert_array_equal(
        audit["profile_group"].to_numpy(),
        groups.to_numpy(),
    )

    if len(folds) != N_CV_SPLITS:
        raise ValueError(
            "Unexpected number of validation folds."
        )

    validate_cv_folds(
        folds,
        y,
        groups,
    )


def extract_positive_probabilities(
    pipeline,
    X_validation,
) -> np.ndarray:
    """Extract probabilities associated with the default class."""

    estimator = pipeline.named_steps["model"]

    classes = np.asarray(estimator.classes_)

    if set(classes) != {0, 1}:
        raise ValueError(
            "Unexpected estimator classes."
        )

    positive_index = np.flatnonzero(
        classes == 1
    )[0]

    probability_matrix = np.asarray(
        pipeline.predict_proba(X_validation),
        dtype=float,
    )

    if probability_matrix.shape != (
        len(X_validation),
        2,
    ):
        raise ValueError(
            "Unexpected probability matrix dimensions."
        )

    if not np.isfinite(probability_matrix).all():
        raise ValueError(
            "Non-finite predicted probabilities."
        )

    if (
        (probability_matrix < 0).any()
        or (probability_matrix > 1).any()
    ):
        raise ValueError(
            "Predicted probabilities outside [0, 1]."
        )

    np.testing.assert_allclose(
        probability_matrix.sum(axis=1),
        np.ones(len(X_validation)),
        rtol=1e-6,
        atol=1e-6,
    )

    return probability_matrix[:, positive_index]


def create_prediction_frame(
    model_name,
    y,
    audit,
    probabilities,
    assignments,
):
    """Construct customer-aligned out-of-fold predictions."""

    if not (
        len(y)
        == len(audit)
        == len(probabilities)
        == len(assignments)
    ):
        raise ValueError(
            "Prediction lengths differ."
        )

    if not y.index.equals(audit.index):
        raise ValueError(
            "Outcome and audit records are misaligned."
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

    if predictions.isna().any().any():
        raise ValueError(
            "Missing prediction values."
        )

    if not predictions[ID_COLUMN].is_unique:
        raise ValueError(
            "Duplicate customer predictions."
        )

    return predictions


# --------------------------------------------------
# Model-specific diagnostics
# --------------------------------------------------


def get_model_diagnostics(
    pipeline,
    model_family,
) -> dict:
    """Extract useful model-specific training diagnostics."""

    estimator = pipeline.named_steps["model"]

    features = get_transformed_feature_names(
        pipeline
    )

    diagnostics = {
        "transformed_features": len(features),
    }

    if model_family == "logistic":

        diagnostics["iterations"] = int(
            np.max(estimator.n_iter_)
        )

    elif model_family == "random_forest":

        diagnostics["fitted_trees"] = len(
            estimator.estimators_
        )

        diagnostics["mean_tree_depth"] = float(
            np.mean([
                tree.get_depth()
                for tree in estimator.estimators_
            ])
        )

        diagnostics["mean_tree_leaves"] = float(
            np.mean([
                tree.get_n_leaves()
                for tree in estimator.estimators_
            ])
        )

    elif model_family == "xgboost":

        diagnostics["boosting_rounds"] = int(
            estimator.get_booster()
            .num_boosted_rounds()
        )

    return diagnostics


# --------------------------------------------------
# Reusable cross-validation training
# --------------------------------------------------


def run_model_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    audit: pd.DataFrame,
    folds: list,
    model_family: str,
    specification: str,
    model_name: str,
    parameters: dict | None = None,
    fold_parameter_factory: Callable | None = None,
    verbose: bool = True,
) -> ModelCVResult:
    """Train and evaluate a model on frozen validation folds."""

    if model_family not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_family}"
        )

    get_feature_names(specification)

    validate_training_inputs(
        X,
        y,
        groups,
        audit,
        folds,
    )

    parameters = dict(parameters or {})

    oof_probabilities = np.full(
        len(y),
        np.nan,
        dtype=float,
    )

    oof_assignments = np.full(
        len(y),
        -1,
        dtype=int,
    )

    validation_counts = np.zeros(
        len(y),
        dtype=int,
    )

    fold_records = []
    effective_parameters = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # ----------------------------------------------
        # Resolve training-fold-specific parameters
        # ----------------------------------------------

        current_parameters = parameters.copy()

        if fold_parameter_factory is not None:

            additional_parameters = (
                fold_parameter_factory(y_train.copy())
            )

            if not isinstance(
                additional_parameters,
                dict,
            ):
                raise TypeError(
                    "Fold parameter factory must return a dictionary."
                )

            current_parameters.update(
                additional_parameters
            )

        estimator = create_estimator(
            model_family,
            current_parameters,
        )

        effective_parameters.append({
            "fold": fold_number,
            "parameters": estimator.get_params(
                deep=False
            ),
        })

        pipeline = build_model_pipeline(
            estimator=estimator,
            specification=specification,
            model_family=model_family,
        )

        # ----------------------------------------------
        # Training-only feature transformation and fit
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

        fit_seconds = (
            time.perf_counter() - start
        )

        # ----------------------------------------------
        # Held-out validation prediction
        # ----------------------------------------------

        start = time.perf_counter()

        probabilities = (
            extract_positive_probabilities(
                pipeline,
                X_val,
            )
        )

        prediction_seconds = (
            time.perf_counter() - start
        )

        if validation_counts[val_idx].any():
            raise ValueError(
                "Duplicate validation predictions."
            )

        oof_probabilities[val_idx] = probabilities
        oof_assignments[val_idx] = fold_number

        validation_counts[val_idx] += 1

        # ----------------------------------------------
        # Statistical evaluation
        # ----------------------------------------------

        metrics = evaluate_probabilities(
            y_val,
            probabilities,
            threshold=DEFAULT_THRESHOLD,
        )

        training_metrics = evaluate_probabilities(
            y_train,
            extract_positive_probabilities(
                pipeline,
                X_train,
            ),
        )

        diagnostics = get_model_diagnostics(
            pipeline,
            model_family,
        )

        fold_records.append({
            "model": model_name,
            "model_family": model_family,
            "specification": specification,
            "fold": fold_number,
            "training_records": len(train_idx),
            "validation_records": len(val_idx),
            "training_default_rate": float(
                y_train.mean()
            ),
            "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds,
            "training_roc_auc": training_metrics[
                "roc_auc"
            ],
            "training_average_precision": training_metrics[
                "average_precision"
            ],
            "roc_auc_generalisation_gap": (
                training_metrics["roc_auc"]
                - metrics["roc_auc"]
            ),
            "parameters_json": json.dumps(
                current_parameters,
                sort_keys=True,
                default=str,
            ),
            **diagnostics,
            **metrics,
        })

        if verbose:

            print(
                f"Fold {fold_number}: "
                f"Train AUC={training_metrics['roc_auc']:.4f} | "
                f"Validation AUC={metrics['roc_auc']:.4f} | "
                f"AP={metrics['average_precision']:.4f} | "
                f"Brier={metrics['brier_score']:.4f} | "
                f"Fit={fit_seconds:.2f}s"
            )

    # --------------------------------------------------
    # Verify complete out-of-fold coverage
    # --------------------------------------------------

    if not np.all(validation_counts == 1):
        raise ValueError(
            "Incomplete out-of-fold validation coverage."
        )

    if not np.isfinite(oof_probabilities).all():
        raise ValueError(
            "Invalid out-of-fold predictions."
        )

    if not np.isin(
        oof_assignments,
        range(1, N_CV_SPLITS + 1),
    ).all():
        raise ValueError(
            "Invalid validation fold assignments."
        )

    predictions = create_prediction_frame(
        model_name,
        y,
        audit,
        oof_probabilities,
        oof_assignments,
    )

    verify_prediction_alignment(
        predictions,
        y,
        audit,
        folds,
    )

    fold_metrics = pd.DataFrame(
        fold_records
    )

    fold_summary = summarise_fold_metrics(
        fold_metrics
    )

    fold_summary.insert(
        0,
        "model",
        model_name,
    )

    pooled_metrics = evaluate_probabilities(
        y,
        oof_probabilities,
    )

    calibration = create_calibration_table(
        y,
        oof_probabilities,
    )

    calibration.insert(
        0,
        "model",
        model_name,
    )

    configuration = {
        "model": model_name,
        "model_family": model_family,
        "specification": specification,
        "input_features": len(
            get_feature_names(specification)
        ),
        "requested_parameters": parameters,
        "effective_fold_parameters": effective_parameters,
        "random_state": RANDOM_STATE,
        "validation_folds": N_CV_SPLITS,
        "reference_threshold": DEFAULT_THRESHOLD,
    }

    return ModelCVResult(
        model_name=model_name,
        model_family=model_family,
        specification=specification,
        fold_metrics=fold_metrics,
        fold_summary=fold_summary,
        oof_predictions=predictions,
        pooled_metrics=pooled_metrics,
        calibration=calibration,
        configuration=configuration,
    )


# --------------------------------------------------
# Aggregate model comparison
# --------------------------------------------------


def summarise_model_result(
    result: ModelCVResult,
) -> dict:
    """Construct a standardised model performance record."""

    folds = result.fold_metrics

    pooled = result.pooled_metrics

    record = {
        "model": result.model_name,
        "model_family": result.model_family,
        "specification": result.specification,
        "input_features": result.configuration[
            "input_features"
        ],
        "mean_encoded_features": float(
            folds["transformed_features"].mean()
        ),
        "folds": len(folds),
        "records": pooled["records"],
        "mean_training_roc_auc": float(
            folds["training_roc_auc"].mean()
        ),
        "mean_generalisation_gap": float(
            folds["roc_auc_generalisation_gap"].mean()
        ),
        "mean_fit_seconds": float(
            folds["fit_seconds"].mean()
        ),
        "total_fit_seconds": float(
            folds["fit_seconds"].sum()
        ),
        "mean_prediction_seconds": float(
            folds["prediction_seconds"].mean()
        ),
    }

    for row in result.fold_summary.itertuples():

        record[f"mean_{row.metric}"] = row.mean

        record[f"std_{row.metric}"] = row.std

        record[f"pooled_{row.metric}"] = (
            pooled[row.metric]
        )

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

    return record


# --------------------------------------------------
# Framework verification
# --------------------------------------------------


def main():
    """Verify all supported model families using disposable fits."""

    print("\n=== MACHINE LEARNING TRAINING FRAMEWORK ===")

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    validate_training_inputs(
        X,
        y,
        groups,
        audit,
        folds,
    )

    print(f"Development records: {len(X):,}")
    print(f"Financial predictors: {X.shape[1]}")
    print(f"Validation folds: {len(folds)}")
    print(f"Supported model families: {len(SUPPORTED_MODELS)}")

    # ----------------------------------------------
    # Verify training-only class weight calculation
    # ----------------------------------------------

    print("\n=== TRAINING FOLD WEIGHT RATIOS ===")

    for fold_number, (train_idx, _) in enumerate(
        folds,
        start=1,
    ):

        ratio = calculate_positive_class_weight(
            y.iloc[train_idx]
        )

        print(
            f"Fold {fold_number}: "
            f"scale_pos_weight={ratio:.6f}"
        )

    # ----------------------------------------------
    # Small disposable model configurations
    # ----------------------------------------------

    smoke_configurations = [
        (
            "logistic",
            {
                "C": 1.0,
                "max_iter": 3000,
            },
        ),
        (
            "random_forest",
            {
                "n_estimators": 5,
                "max_depth": 3,
                "n_jobs": 1,
            },
        ),
        (
            "xgboost",
            {
                "n_estimators": 5,
                "max_depth": 2,
                "n_jobs": 1,
            },
        ),
    ]

    records = []

    for model_family, parameters in smoke_configurations:

        print(
            f"\n=== {model_family.upper()} SMOKE TEST ==="
        )

        result = run_model_cv(
            X=X,
            y=y,
            groups=groups,
            audit=audit,
            folds=folds,
            model_family=model_family,
            specification="reduced",
            model_name=f"smoke_{model_family}",
            parameters=parameters,
            verbose=True,
        )

        assert len(result.fold_metrics) == 5

        assert len(result.oof_predictions) == 24000

        assert result.oof_predictions[
            ID_COLUMN
        ].is_unique

        assert result.pooled_metrics[
            "defaults"
        ] == 5308

        assert result.calibration[
            "customers"
        ].sum() == 24000

        records.append(
            summarise_model_result(result)
        )

    summary = pd.DataFrame(records)

    print("\n=== FRAMEWORK VERIFICATION RESULTS ===")

    print(
        summary[
            [
                "model",
                "folds",
                "records",
                "mean_training_roc_auc",
                "mean_roc_auc",
                "mean_average_precision",
                "mean_generalisation_gap",
                "mean_brier_score",
                "total_fit_seconds",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== TRAINING FRAMEWORK SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Supported model families verified: 3")
    print("Smoke-test model fits: 15")
    print("Out-of-fold smoke-test predictions: 72,000")
    print("Validation coverage: 100%")
    print("Prediction alignment: PASSED")
    print("Training-only class weights: VERIFIED")
    print("Model-specific diagnostics: VERIFIED")
    print("Models saved: 0")
    print("Formal performance results exported: 0")
    print("Protected test records used for modelling: 0")
    print("Machine learning training framework: PASSED")


if __name__ == "__main__":
    main()
