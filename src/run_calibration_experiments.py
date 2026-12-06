
"""Formal nested calibration experiments for shortlisted models."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    N_CV_SPLITS,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.calibration_cv import (
    INNER_SPLITS,
    load_frozen_nested_folds,
    verify_calibration_integrity,
)

from src.calibration import (
    CALIBRATION_METHODS,
    calculate_calibration_diagnostics,
)

from src.calibration_training import (
    load_candidate_configurations,
    run_nested_calibration_cv,
    verify_uncalibrated_reference,
)

from src.compare_features import (
    verify_prediction_alignment,
)

from src.evaluation import (
    evaluate_probabilities,
    METRIC_DIRECTIONS,
)

from src.consolidate_predictions import (
    calculate_sha256,
)

from src.baseline_xgboost import (
    make_json_safe,
)

from src.visualise_optimised_models import (
    verify_comparison_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)

EXPECTED_BASE_MODELS = 10

EXPECTED_COMBINATIONS = (
    EXPECTED_BASE_MODELS * len(CALIBRATION_METHODS)
)

EXPECTED_BASE_FITS = (
    EXPECTED_BASE_MODELS
    * N_CV_SPLITS
    * (INNER_SPLITS + 1)
)

EXPECTED_CALIBRATOR_FITS = (
    EXPECTED_BASE_MODELS
    * N_CV_SPLITS
    * 2
)


# --------------------------------------------------
# Verify preceding analytical outputs
# --------------------------------------------------


def load_reference_predictions():
    """Load verified Stage 6 shortlisted predictions."""

    verify_comparison_integrity()

    path = (
        PREDICTION_DIR
        / "shortlist_predictions_long.csv"
    )

    predictions = pd.read_csv(
        path,
        dtype={"profile_group": "uint64"},
    )

    if predictions.shape != (240000, 7):

        raise ValueError(
            "Unexpected reference prediction dimensions."
        )

    if predictions.isna().any().any():

        raise ValueError(
            "Missing reference predictions."
        )

    if predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError(
            "Duplicate reference predictions."
        )

    if predictions["model"].nunique() != 10:

        raise ValueError(
            "Incorrect reference model count."
        )

    return predictions


# --------------------------------------------------
# Independent result reconciliation
# --------------------------------------------------


def verify_calibration_result(
    result,
    y,
    audit,
    outer_folds,
):
    """Audit each model-method result from its predictions."""

    if result.base_model_fits != 25:

        raise ValueError(
            "Incorrect candidate base model fit count."
        )

    if result.calibrator_fits != 10:

        raise ValueError(
            "Incorrect candidate calibrator fit count."
        )

    if len(result.fold_metrics) != 15:

        raise ValueError(
            "Incorrect candidate fold metric count."
        )

    if len(result.pooled_metrics) != 3:

        raise ValueError(
            "Incorrect candidate pooled metric count."
        )

    if len(result.fit_diagnostics) != 25:

        raise ValueError(
            "Incorrect model fitting diagnostic count."
        )

    if len(result.calibrator_metadata) != 15:

        raise ValueError(
            "Incorrect calibration metadata count."
        )

    if result.oof_predictions.shape != (
        len(y) * 3,
        10,
    ):

        raise ValueError(
            "Incorrect candidate prediction dimensions."
        )

    reference = (
        result.oof_predictions.loc[
            result.oof_predictions[
                "calibration_method"
            ].eq("uncalibrated")
        ]
        .reset_index(drop=True)
    )

    records = []

    for method in CALIBRATION_METHODS:

        predictions = (
            result.oof_predictions.loc[
                result.oof_predictions[
                    "calibration_method"
                ].eq(method)
            ]
            .reset_index(drop=True)
        )

        verify_prediction_alignment(
            predictions,
            y,
            audit,
            outer_folds,
        )

        np.testing.assert_array_equal(
            predictions["original_probability"],
            reference["predicted_probability"],
        )

        stored_folds = (
            result.fold_metrics.loc[
                result.fold_metrics[
                    "calibration_method"
                ].eq(method)
            ]
            .set_index("fold")
            .sort_index()
        )

        np.testing.assert_array_equal(
            stored_folds.index.to_numpy(),
            np.arange(1, N_CV_SPLITS + 1),
        )

        for number, (_, val_idx) in enumerate(
            outer_folds,
            start=1,
        ):

            recalculated = evaluate_probabilities(
                y.iloc[val_idx],
                predictions.iloc[val_idx][
                    "predicted_probability"
                ],
            )

            stored = stored_folds.loc[number]

            for metric, value in recalculated.items():

                np.testing.assert_allclose(
                    value,
                    stored[metric],
                    rtol=1e-9,
                    atol=1e-12,
                    err_msg=(
                        f"{result.model_name}, "
                        f"{method}, fold {number}, "
                        f"{metric}"
                    ),
                )

        pooled = evaluate_probabilities(
            predictions[TARGET],
            predictions["predicted_probability"],
        )

        stored_pooled = (
            result.pooled_metrics.loc[
                result.pooled_metrics[
                    "calibration_method"
                ].eq(method)
            ].iloc[0]
        )

        for metric, value in pooled.items():

            np.testing.assert_allclose(
                value,
                stored_pooled[metric],
                rtol=1e-9,
                atol=1e-12,
            )

        diagnostics = calculate_calibration_diagnostics(
            predictions[TARGET],
            predictions["predicted_probability"],
        )

        for metric, value in diagnostics.items():

            if isinstance(value, str):

                if stored_pooled[metric] != value:

                    raise ValueError(
                        "Diagnostic status mismatch."
                    )

            else:

                np.testing.assert_allclose(
                    value,
                    stored_pooled[metric],
                    rtol=1e-8,
                    atol=1e-10,
                    equal_nan=True,
                )

        calibration = result.calibration_tables.loc[
            result.calibration_tables[
                "calibration_method"
            ].eq(method)
        ]

        if calibration["customers"].sum() != len(y):

            raise ValueError(
                "Incomplete calibration table coverage."
            )

        records.append({
            "base_model": result.model_name,
            "calibration_method": method,
            "customers": len(predictions),
            "validation_folds": len(stored_folds),
            "defaults": pooled["defaults"],
            "validation_coverage": 1.0,
            "prediction_alignment": "passed",
            "fold_metric_reconciliation": "passed",
            "pooled_metric_reconciliation": "passed",
            "diagnostic_reconciliation": "passed",
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Calibration experiment leaderboard
# --------------------------------------------------


def create_calibration_leaderboard(
    pooled_metrics,
    fold_metrics,
):
    """Combine pooled diagnostics and mean fold performance."""

    records = []

    for row in pooled_metrics.to_dict("records"):

        name = row["model"]

        folds = fold_metrics.loc[
            fold_metrics["model"].eq(name)
        ]

        if len(folds) != N_CV_SPLITS:

            raise ValueError(
                "Incomplete leaderboard fold coverage."
            )

        record = dict(row)

        for metric in METRIC_DIRECTIONS:

            record[f"mean_{metric}"] = float(
                folds[metric].mean()
            )

            record[f"std_{metric}"] = float(
                folds[metric].std(ddof=1)
            )

            record[f"pooled_{metric}"] = row[metric]

        for metric in [
            "calibration_in_the_large",
            "calibration_intercept",
            "calibration_slope",
            "maximum_calibration_error",
            "root_mean_squared_calibration_error",
            "calibration_gap",
        ]:

            record[f"mean_{metric}"] = float(
                folds[metric].mean()
            )

            record[f"std_{metric}"] = float(
                folds[metric].std(ddof=1)
            )

        record["folds"] = len(folds)

        records.append(record)

    leaderboard = pd.DataFrame(records)

    dummy = pd.read_csv(
        TABLE_DIR / "ml_baseline_leaderboard.csv"
    )

    dummy_brier = dummy.loc[
        dummy["model"].eq("dummy_prior"),
        "pooled_brier_score",
    ].iloc[0]

    leaderboard["pooled_brier_skill_score"] = (
        1
        - leaderboard["pooled_brier_score"]
        / dummy_brier
    )

    leaderboard = leaderboard.sort_values(
        [
            "pooled_brier_score",
            "pooled_log_loss",
            "mean_roc_auc",
            "model",
        ],
        ascending=[
            True,
            True,
            False,
            True,
        ],
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "brier_rank",
        np.arange(1, len(leaderboard) + 1),
    )

    auc_order = leaderboard.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
            "model",
        ],
        ascending=[False, False, True],
    )["model"]

    auc_ranks = {
        name: rank
        for rank, name in enumerate(
            auc_order,
            start=1,
        )
    }

    leaderboard["discrimination_rank"] = (
        leaderboard["model"].map(auc_ranks)
    )

    return leaderboard


# --------------------------------------------------
# Within-model calibration improvement
# --------------------------------------------------


def create_calibration_improvements(leaderboard):
    """Compare calibration methods against their own base model."""

    records = []

    for base_model, subset in leaderboard.groupby(
        "base_model",
        sort=False,
    ):

        if len(subset) != 3:

            raise ValueError(
                "Incomplete calibration comparison."
            )

        reference = subset.loc[
            subset["calibration_method"].eq(
                "uncalibrated"
            )
        ].iloc[0]

        for method in ["sigmoid", "isotonic"]:

            candidate = subset.loc[
                subset["calibration_method"].eq(
                    method
                )
            ].iloc[0]

            brier_improvement = (
                reference["pooled_brier_score"]
                - candidate["pooled_brier_score"]
            )

            ece_improvement = (
                reference[
                    "pooled_expected_calibration_error"
                ]
                - candidate[
                    "pooled_expected_calibration_error"
                ]
            )

            records.append({
                "base_model": base_model,
                "model_family": candidate["model_family"],
                "specification": candidate["specification"],
                "class_weight": candidate["class_weight"],
                "calibration_method": method,
                "reference_brier_score": (
                    reference["pooled_brier_score"]
                ),
                "calibrated_brier_score": (
                    candidate["pooled_brier_score"]
                ),
                "brier_improvement": brier_improvement,
                "brier_reduction_percent": (
                    100 * brier_improvement
                    / reference["pooled_brier_score"]
                ),
                "log_loss_improvement": (
                    reference["pooled_log_loss"]
                    - candidate["pooled_log_loss"]
                ),
                "ece_improvement": ece_improvement,
                "mean_roc_auc_difference": (
                    candidate["mean_roc_auc"]
                    - reference["mean_roc_auc"]
                ),
                "pooled_roc_auc_difference": (
                    candidate["pooled_roc_auc"]
                    - reference["pooled_roc_auc"]
                ),
                "mean_ap_difference": (
                    candidate["mean_average_precision"]
                    - reference["mean_average_precision"]
                ),
                "original_calibration_gap": (
                    reference["calibration_gap"]
                ),
                "calibrated_calibration_gap": (
                    candidate["calibration_gap"]
                ),
                "original_calibration_slope": (
                    reference["calibration_slope"]
                ),
                "calibrated_calibration_slope": (
                    candidate["calibration_slope"]
                ),
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# Paired fold comparisons
# --------------------------------------------------


def create_paired_calibration_comparison(
    fold_metrics,
):
    """Compare calibrated and uncalibrated outer-fold metrics."""

    records = []

    for base_model, subset in fold_metrics.groupby(
        "base_model",
        sort=False,
    ):

        reference = (
            subset.loc[
                subset["calibration_method"].eq(
                    "uncalibrated"
                )
            ]
            .set_index("fold")
            .sort_index()
        )

        for method in ["sigmoid", "isotonic"]:

            candidate = (
                subset.loc[
                    subset["calibration_method"].eq(
                        method
                    )
                ]
                .set_index("fold")
                .sort_index()
            )

            if not candidate.index.equals(
                reference.index
            ):

                raise ValueError(
                    "Paired outer folds differ."
                )

            if len(candidate) != N_CV_SPLITS:

                raise ValueError(
                    "Incomplete paired comparison."
                )

            for metric, direction in (
                METRIC_DIRECTIONS.items()
            ):

                differences = (
                    candidate[metric]
                    - reference[metric]
                )

                improvements = (
                    -differences
                    if direction == "lower"
                    else differences
                )

                records.append({
                    "base_model": base_model,
                    "calibration_method": method,
                    "metric": metric,
                    "preferred_direction": direction,
                    "reference_mean": float(
                        reference[metric].mean()
                    ),
                    "calibrated_mean": float(
                        candidate[metric].mean()
                    ),
                    "mean_difference": float(
                        differences.mean()
                    ),
                    "std_difference": float(
                        differences.std(ddof=1)
                    ),
                    "folds_improved": int(
                        improvements.gt(1e-10).sum()
                    ),
                    "folds_worsened": int(
                        improvements.lt(-1e-10).sum()
                    ),
                    "folds_tied": int(
                        improvements.abs().le(1e-10).sum()
                    ),
                })

    return pd.DataFrame(records)


# --------------------------------------------------
# Method-level summary
# --------------------------------------------------


def create_method_summary(
    leaderboard,
    improvements,
):
    """Summarise descriptive performance by calibration method."""

    records = []

    for method in CALIBRATION_METHODS:

        subset = leaderboard.loc[
            leaderboard["calibration_method"].eq(
                method
            )
        ]

        brier_leader = subset.loc[
            subset["pooled_brier_score"].idxmin()
        ]

        log_loss_leader = subset.loc[
            subset["pooled_log_loss"].idxmin()
        ]

        auc_leader = subset.loc[
            subset["mean_roc_auc"].idxmax()
        ]

        ece_leader = subset.loc[
            subset[
                "pooled_expected_calibration_error"
            ].idxmin()
        ]

        method_improvements = improvements.loc[
            improvements["calibration_method"].eq(
                method
            )
        ]

        records.append({
            "calibration_method": method,
            "base_models": len(subset),
            "mean_candidate_brier_score": float(
                subset["pooled_brier_score"].mean()
            ),
            "lowest_pooled_brier_score": (
                brier_leader["pooled_brier_score"]
            ),
            "best_brier_model": brier_leader["base_model"],
            "lowest_pooled_log_loss": (
                log_loss_leader["pooled_log_loss"]
            ),
            "best_log_loss_model": (
                log_loss_leader["base_model"]
            ),
            "highest_mean_roc_auc": (
                auc_leader["mean_roc_auc"]
            ),
            "best_auc_model": auc_leader["base_model"],
            "lowest_pooled_ece": (
                ece_leader[
                    "pooled_expected_calibration_error"
                ]
            ),
            "best_ece_model": ece_leader["base_model"],
            "models_with_brier_improvement": (
                int(
                    method_improvements[
                        "brier_improvement"
                    ].gt(0).sum()
                )
                if method != "uncalibrated"
                else 0
            ),
            "models_with_log_loss_improvement": (
                int(
                    method_improvements[
                        "log_loss_improvement"
                    ].gt(0).sum()
                )
                if method != "uncalibrated"
                else 0
            ),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Aggregate prediction validation
# --------------------------------------------------


def verify_combined_predictions(
    predictions,
    expected_customers,
):
    """Validate complete customer-method coverage."""

    expected_rows = (
        expected_customers * EXPECTED_COMBINATIONS
    )

    if predictions.shape != (
        expected_rows,
        10,
    ):

        raise ValueError(
            "Incorrect aggregate prediction dimensions."
        )

    if predictions.isna().any().any():

        raise ValueError(
            "Missing aggregate predictions."
        )

    if predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError(
            "Duplicate customer-model-method predictions."
        )

    if predictions["model"].nunique() != (
        EXPECTED_COMBINATIONS
    ):

        raise ValueError(
            "Incorrect model-method coverage."
        )

    if not predictions.groupby(
        "model"
    ).size().eq(expected_customers).all():

        raise ValueError(
            "Incomplete prediction coverage per method."
        )

    if not predictions.groupby(
        ID_COLUMN
    )["model"].nunique().eq(
        EXPECTED_COMBINATIONS
    ).all():

        raise ValueError(
            "Incomplete prediction coverage per customer."
        )

    for column in [
        TARGET,
        "profile_group",
        "validation_fold",
    ]:

        consistent = (
            predictions.groupby(ID_COLUMN)[column]
            .nunique()
            .eq(1)
            .all()
        )

        if not consistent:

            raise ValueError(
                f"Inconsistent customer attribute: {column}"
            )

    for column in [
        "predicted_probability",
        "original_probability",
    ]:

        values = predictions[column].to_numpy()

        if not np.isfinite(values).all():

            raise ValueError(
                "Non-finite aggregate probabilities."
            )

        if ((values < 0) | (values > 1)).any():

            raise ValueError(
                "Invalid aggregate probability bounds."
            )


# --------------------------------------------------
# Wide prediction format
# --------------------------------------------------


def create_wide_predictions(predictions):

    wide = (
        predictions.pivot(
            index=[
                ID_COLUMN,
                "profile_group",
                "validation_fold",
                TARGET,
            ],
            columns="model",
            values="predicted_probability",
        )
        .reset_index()
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    wide.columns.name = None

    if wide.shape != (
        24000,
        4 + EXPECTED_COMBINATIONS,
    ):

        raise ValueError(
            "Incorrect wide prediction dimensions."
        )

    if wide.isna().any().any():

        raise ValueError(
            "Missing wide-format probabilities."
        )

    return wide


# --------------------------------------------------
# Main formal calibration experiment
# --------------------------------------------------


def main():

    start = time.perf_counter()

    print("\n=== FORMAL NESTED CALIBRATION EXPERIMENTS ===")

    reference_predictions = (
        load_reference_predictions()
    )

    verify_calibration_integrity()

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

    print(f"Development customers: {len(X):,}")

    print(f"Shortlisted base models: {len(candidates)}")

    print(
        f"Calibration methods: "
        f"{CALIBRATION_METHODS}"
    )

    print(
        f"Planned model-method combinations: "
        f"{EXPECTED_COMBINATIONS}"
    )

    print(
        f"Planned base model fits: "
        f"{EXPECTED_BASE_FITS}"
    )

    print(
        f"Planned calibrator fits: "
        f"{EXPECTED_CALIBRATOR_FITS}"
    )

    fold_frames = []

    summary_frames = []

    prediction_frames = []

    pooled_frames = []

    calibration_frames = []

    fit_frames = []

    audit_frames = []

    calibrator_records = []

    reproduced_references = 0

    base_model_fits = 0

    calibrator_fits = 0

    # --------------------------------------------------
    # Evaluate all ten shortlisted candidates
    # --------------------------------------------------

    for index, candidate in enumerate(
        candidates,
        start=1,
    ):

        print(
            f"\n[{index:02d}/{len(candidates)}] "
            f"{candidate['model']}",
            flush=True,
        )

        result = run_nested_calibration_cv(
            candidate=candidate,
            X=X,
            y=y,
            groups=groups,
            audit=audit,
            outer_folds=outer_folds,
            nested_folds=nested_folds,
            verbose=True,
        )

        verified = verify_uncalibrated_reference(
            result,
            reference_predictions,
        )

        reproduced_references += int(verified)

        model_audit = verify_calibration_result(
            result,
            y,
            audit,
            outer_folds,
        )

        audit_frames.append(model_audit)

        fold_frames.append(result.fold_metrics)

        summary_frames.append(result.fold_summary)

        prediction_frames.append(
            result.oof_predictions
        )

        pooled_frames.append(result.pooled_metrics)

        calibration_frames.append(
            result.calibration_tables
        )

        fit_frames.append(result.fit_diagnostics)

        calibrator_records.extend(
            result.calibrator_metadata
        )

        base_model_fits += result.base_model_fits

        calibrator_fits += result.calibrator_fits

        print(
            result.pooled_metrics[
                [
                    "calibration_method",
                    "roc_auc",
                    "brier_score",
                    "log_loss",
                    "expected_calibration_error",
                    "calibration_slope",
                ]
            ].round(6).to_string(index=False)
        )

        print(
            "Original prediction reproduction: PASSED"
        )

        print(
            "Independent metric reconciliation: PASSED"
        )

    # --------------------------------------------------
    # Consolidate all experiment results
    # --------------------------------------------------

    fold_metrics = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    fold_summary = pd.concat(
        summary_frames,
        ignore_index=True,
    )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    pooled_metrics = pd.concat(
        pooled_frames,
        ignore_index=True,
    )

    calibration_tables = pd.concat(
        calibration_frames,
        ignore_index=True,
    )

    fit_diagnostics = pd.concat(
        fit_frames,
        ignore_index=True,
    )

    audit_summary = pd.concat(
        audit_frames,
        ignore_index=True,
    )

    calibrator_parameters = pd.DataFrame(
        calibrator_records
    )

    if reproduced_references != EXPECTED_BASE_MODELS:

        raise ValueError(
            "Incomplete baseline reproduction."
        )

    if base_model_fits != EXPECTED_BASE_FITS:

        raise ValueError(
            "Incorrect total base model fits."
        )

    if calibrator_fits != EXPECTED_CALIBRATOR_FITS:

        raise ValueError(
            "Incorrect total calibrator fits."
        )

    if len(fold_metrics) != 150:

        raise ValueError(
            "Incorrect aggregate fold metric count."
        )

    if fold_metrics.duplicated(
        ["model", "fold"]
    ).any():

        raise ValueError(
            "Duplicate model-method-fold results."
        )

    if len(pooled_metrics) != 30:

        raise ValueError(
            "Incorrect pooled metric count."
        )

    if len(audit_summary) != 30:

        raise ValueError(
            "Incomplete calibration audit."
        )

    if len(fit_diagnostics) != 250:

        raise ValueError(
            "Incorrect aggregate fit diagnostics."
        )

    if len(calibrator_parameters) != 150:

        raise ValueError(
            "Incorrect calibration parameter count."
        )

    if calibrator_parameters.duplicated(
        ["model", "outer_fold", "method"]
    ).any():

        raise ValueError(
            "Duplicate calibrator metadata."
        )

    verify_combined_predictions(
        predictions,
        expected_customers=len(X),
    )

    wide_predictions = create_wide_predictions(
        predictions
    )

    # --------------------------------------------------
    # Comparative experiment summaries
    # --------------------------------------------------

    leaderboard = create_calibration_leaderboard(
        pooled_metrics,
        fold_metrics,
    )

    improvements = create_calibration_improvements(
        leaderboard
    )

    paired = create_paired_calibration_comparison(
        fold_metrics
    )

    method_summary = create_method_summary(
        leaderboard,
        improvements,
    )

    if len(leaderboard) != 30:

        raise ValueError(
            "Incomplete calibration leaderboard."
        )

    if len(improvements) != 20:

        raise ValueError(
            "Incorrect calibration improvement count."
        )

    expected_paired = (
        EXPECTED_BASE_MODELS
        * 2
        * len(METRIC_DIRECTIONS)
    )

    if len(paired) != expected_paired:

        raise ValueError(
            "Incorrect paired calibration comparisons."
        )

    if len(method_summary) != 3:

        raise ValueError(
            "Incomplete method summary."
        )

    # --------------------------------------------------
    # Export formal experiment outputs
    # --------------------------------------------------

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_frames = {
        TABLE_DIR / "calibration_experiment_leaderboard.csv":
            leaderboard,

        TABLE_DIR / "calibration_experiment_fold_metrics.csv":
            fold_metrics,

        TABLE_DIR / "calibration_experiment_fold_summary.csv":
            fold_summary,

        TABLE_DIR / "calibration_experiment_pooled_metrics.csv":
            pooled_metrics,

        TABLE_DIR / "calibration_experiment_reliability.csv":
            calibration_tables,

        TABLE_DIR / "calibration_experiment_fit_diagnostics.csv":
            fit_diagnostics,

        TABLE_DIR / "calibration_experiment_parameters.csv":
            calibrator_parameters,

        TABLE_DIR / "calibration_experiment_audit.csv":
            audit_summary,

        TABLE_DIR / "calibration_experiment_improvements.csv":
            improvements,

        TABLE_DIR / "calibration_experiment_paired_comparison.csv":
            paired,

        TABLE_DIR / "calibration_method_summary.csv":
            method_summary,

        PREDICTION_DIR / "calibration_predictions_long.csv":
            predictions,

        PREDICTION_DIR / "calibration_predictions_wide.csv":
            wide_predictions,
    }

    exported_files = []

    for path, frame in output_frames.items():

        frame.to_csv(
            path,
            index=False,
        )

        exported_files.append(path)

    # --------------------------------------------------
    # Reproducibility metadata
    # --------------------------------------------------

    dependency_files = [
        "partition_lock.json",
        "cv_lock.json",
        "calibration_cv_lock.json",
        "provisional_candidate_manifest.json",
        "optimised_model_comparison_metadata.json",
    ]

    metadata = {
        "dataset": "development",
        "evaluation_method": (
            "nested_group_aware_cross_fitted_calibration"
        ),
        "base_models": len(candidates),
        "calibration_methods": CALIBRATION_METHODS,
        "model_method_combinations": len(leaderboard),
        "development_customers": len(X),
        "development_defaults": int(y.sum()),
        "outer_folds": N_CV_SPLITS,
        "inner_folds_per_outer_fold": INNER_SPLITS,
        "base_model_fits": base_model_fits,
        "inner_model_fits": (
            len(candidates)
            * N_CV_SPLITS
            * INNER_SPLITS
        ),
        "outer_model_fits": (
            len(candidates) * N_CV_SPLITS
        ),
        "calibrator_fits": calibrator_fits,
        "identity_transformations": (
            len(candidates) * N_CV_SPLITS
        ),
        "reproduced_references": reproduced_references,
        "prediction_records": len(predictions),
        "model_method_fold_records": len(fold_metrics),
        "calibrator_metadata_records": len(
            calibrator_parameters
        ),
        "paired_comparisons": len(paired),
        "best_observed_brier_configuration": (
            leaderboard.iloc[0]["model"]
        ),
        "final_model_selected": False,
        "final_threshold_selected": False,
        "protected_test_records_used": 0,
        "dependencies": {
            filename: calculate_sha256(
                TABLE_DIR / filename
            )
            for filename in dependency_files
        },
        "outputs": {
            path.relative_to(PROJECT_ROOT).as_posix(): {
                "sha256": calculate_sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in exported_files
        },
    }

    metadata_path = (
        TABLE_DIR
        / "calibration_experiment_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            make_json_safe(metadata),
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------
    # Formal result reporting
    # --------------------------------------------------

    print("\n=== CALIBRATION LEADERBOARD: TOP 15 ===")

    print(
        leaderboard[
            [
                "brier_rank",
                "base_model",
                "calibration_method",
                "mean_roc_auc",
                "pooled_brier_score",
                "pooled_log_loss",
                "pooled_expected_calibration_error",
                "calibration_slope",
            ]
        ].head(15).round(6).to_string(index=False)
    )

    print("\n=== CALIBRATION IMPROVEMENTS ===")

    print(
        improvements[
            [
                "base_model",
                "calibration_method",
                "brier_improvement",
                "brier_reduction_percent",
                "log_loss_improvement",
                "ece_improvement",
                "mean_roc_auc_difference",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== CALIBRATION METHOD SUMMARY ===")

    print(
        method_summary[
            [
                "calibration_method",
                "base_models",
                "lowest_pooled_brier_score",
                "lowest_pooled_log_loss",
                "highest_mean_roc_auc",
                "lowest_pooled_ece",
                "models_with_brier_improvement",
                "models_with_log_loss_improvement",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PAIRED BRIER SCORE COMPARISONS ===")

    print(
        paired.loc[
            paired["metric"].eq("brier_score"),
            [
                "base_model",
                "calibration_method",
                "mean_difference",
                "folds_improved",
                "folds_worsened",
                "folds_tied",
            ],
        ].round(6).to_string(index=False)
    )

    print("\n=== CALIBRATOR FIT STATUS ===")

    print(
        calibrator_parameters.groupby(
            ["method", "fit_status"]
        ).size().rename(
            "records"
        ).reset_index().to_string(index=False)
    )

    print("\n=== BEST OBSERVED PROBABILITY CONFIGURATION ===")

    leader = leaderboard.iloc[0]

    print(f"Base model: {leader['base_model']}")

    print(
        f"Calibration method: "
        f"{leader['calibration_method']}"
    )

    print(
        f"Mean validation ROC-AUC: "
        f"{leader['mean_roc_auc']:.6f}"
    )

    print(
        f"Pooled ROC-AUC: "
        f"{leader['pooled_roc_auc']:.6f}"
    )

    print(
        f"Pooled Brier score: "
        f"{leader['pooled_brier_score']:.6f}"
    )

    print(
        f"Pooled log loss: "
        f"{leader['pooled_log_loss']:.6f}"
    )

    print(
        f"Pooled ECE: "
        f"{leader['pooled_expected_calibration_error']:.6f}"
    )

    print(
        f"Calibration slope: "
        f"{leader['calibration_slope']:.6f}"
    )

    print(
        f"Mean predicted PD: "
        f"{leader['mean_predicted_probability']:.6f}"
    )

    print("\n=== EXPORTED FILES ===")

    for path in [
        *exported_files,
        metadata_path,
    ]:

        print(
            path.relative_to(PROJECT_ROOT)
        )

    elapsed = time.perf_counter() - start

    print("\n=== FORMAL CALIBRATION EXPERIMENT SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Calibration CV integrity: PASSED")
    print("Model shortlist integrity: PASSED")
    print(f"Base models evaluated: {len(candidates)}")
    print(f"Calibration methods: {len(CALIBRATION_METHODS)}")
    print(f"Model-method combinations: {len(leaderboard)}")
    print("Inner model fits: 200")
    print("Outer model fits: 50")
    print(f"Total base model fits: {base_model_fits}")
    print(f"Calibrator fits: {calibrator_fits}")
    print("Identity transformations: 50")

    print(
        f"Original references reproduced: "
        f"{reproduced_references}/10"
    )

    print(
        f"Out-of-fold predictions: "
        f"{len(predictions):,}"
    )

    print(
        f"Model-method-fold records: "
        f"{len(fold_metrics)}"
    )

    print(
        f"Calibrator metadata records: "
        f"{len(calibrator_parameters)}"
    )

    print(f"Paired comparisons: {len(paired)}")
    print(f"Long prediction dimensions: {predictions.shape}")
    print(f"Wide prediction dimensions: {wide_predictions.shape}")
    print("Validation coverage: 100%")
    print("Missing predictions: 0")
    print("Duplicate customer-model-method pairs: 0")
    print("Prediction alignment: PASSED")
    print("Independent metric reconciliation: PASSED")
    print("Aggregate CSV tables generated: 11")
    print("Prediction CSV files generated: 2")
    print("Metadata JSON files generated: 1")
    print("Final model selected: NO")
    print("Final threshold selected: NO")
    print("Final fitted models saved: 0")
    print("Protected test records used: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Formal calibration experiments: PASSED")


if __name__ == "__main__":
    main()
