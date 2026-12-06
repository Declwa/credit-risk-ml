
"""Targeted XGBoost hyperparameter optimisation."""

import json
import time

from itertools import product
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
    run_model_cv,
    summarise_model_result,
    calculate_positive_class_weight,
)

from src.compare_features import (
    verify_prediction_alignment,
    COMPARISON_METRICS,
)

from src.consolidate_predictions import (
    calculate_sha256,
)

from src.baseline_xgboost import (
    XGB_PARAMETERS,
    make_json_safe,
)

from src.tune_logistic import (
    verify_ml_baseline_integrity,
    rank_search_results,
    export_selected_candidate,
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

WEIGHTING_OPTIONS = [
    "none",
    "balanced",
]


# --------------------------------------------------
# Structured boosting search profiles
# --------------------------------------------------


BOOSTING_PROFILES = {
    "reference": {
        "max_depth": 4,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },
    "shallow": {
        "max_depth": 2,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },
    "conservative": {
        "max_depth": 3,
        "n_estimators": 300,
        "learning_rate": 0.03,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 5.0,
        "gamma": 0.0,
    },
    "moderate": {
        "max_depth": 3,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },
    "slow_learning": {
        "max_depth": 3,
        "n_estimators": 500,
        "learning_rate": 0.02,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 5.0,
        "gamma": 0.0,
    },
    "regularised": {
        "max_depth": 4,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
        "gamma": 0.1,
    },
    "deeper_regularised": {
        "max_depth": 5,
        "n_estimators": 300,
        "learning_rate": 0.03,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 10.0,
        "gamma": 0.1,
    },
    "strong_regularisation": {
        "max_depth": 3,
        "n_estimators": 400,
        "learning_rate": 0.03,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 10.0,
        "gamma": 0.2,
    },
}


EXPECTED_CONFIGURATIONS = (
    len(SPECIFICATIONS)
    * len(BOOSTING_PROFILES)
    * len(WEIGHTING_OPTIONS)
)


# --------------------------------------------------
# Previous optimisation integrity
# --------------------------------------------------


def verify_previous_tuning(family):
    """Verify previous optimisation files and frozen locks."""

    metadata_path = (
        TABLE_DIR / f"{family}_tuning_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if metadata["model_family"] != family:
        raise ValueError("Incorrect tuning model family.")

    if metadata["protected_test_records_used"] != 0:
        raise ValueError("Unexpected test dataset usage.")

    for relative_path, details in (
        metadata["outputs"].items()
    ):

        path = PROJECT_ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != details["size_bytes"]:
            raise ValueError(
                f"Tuning output size mismatch: {path}"
            )

        if calculate_sha256(path) != details["sha256"]:
            raise ValueError(
                f"Tuning output checksum mismatch: {path}"
            )

    dependencies = {
        "partition_lock_sha256": "partition_lock.json",
        "cv_lock_sha256": "cv_lock.json",
        "baseline_metadata_sha256": "ml_baseline_metadata.json",
    }

    for key, filename in dependencies.items():

        if metadata[key] != calculate_sha256(
            TABLE_DIR / filename
        ):

            raise ValueError(
                f"Dependency checksum mismatch: {filename}"
            )

    print(f"{family} optimisation integrity: PASSED")

    return pd.read_csv(
        TABLE_DIR / f"{family}_tuning_results.csv"
    )


# --------------------------------------------------
# Search configuration
# --------------------------------------------------


def create_model_name(specification, profile, weighting):

    weight_label = (
        "unweighted"
        if weighting == "none"
        else "balanced"
    )

    return (
        f"xgboost_{specification}_"
        f"{weight_label}_{profile}"
    )


def create_search_grid():
    """Create all predetermined boosting configurations."""

    grid = []

    for specification, profile, weighting in product(
        SPECIFICATIONS,
        BOOSTING_PROFILES,
        WEIGHTING_OPTIONS,
    ):

        grid.append({
            "model": create_model_name(
                specification,
                profile,
                weighting,
            ),
            "specification": specification,
            "profile": profile,
            "class_weight": weighting,
        })

    names = [row["model"] for row in grid]

    if len(names) != EXPECTED_CONFIGURATIONS:
        raise ValueError("Incorrect search grid size.")

    if len(names) != len(set(names)):
        raise ValueError("Duplicate model identifiers.")

    return grid


def resolve_parameters(configuration):
    """Combine baseline settings with a boosting profile."""

    profile = BOOSTING_PROFILES[
        configuration["profile"]
    ]

    return {
        **XGB_PARAMETERS,
        **profile,
        "scale_pos_weight": 1.0,
    }


def balanced_fold_parameters(y_train):
    """Calculate XGBoost weighting from training outcomes."""

    return {
        "scale_pos_weight": (
            calculate_positive_class_weight(y_train)
        )
    }


# --------------------------------------------------
# Candidate verification
# --------------------------------------------------


def verify_candidate_result(
    result,
    configuration,
    y,
    audit,
    folds,
):
    """Verify prediction alignment and effective parameters."""

    if result.model_family != "xgboost":
        raise ValueError("Incorrect model family.")

    if len(result.fold_metrics) != N_CV_SPLITS:
        raise ValueError("Incorrect candidate fold count.")

    verify_prediction_alignment(
        result.oof_predictions,
        y,
        audit,
        folds,
    )

    parameters = resolve_parameters(configuration)

    if not result.fold_metrics["boosting_rounds"].eq(
        parameters["n_estimators"]
    ).all():

        raise ValueError(
            "Unexpected number of boosting rounds."
        )

    diagnostic_columns = [
        "boosting_rounds",
        "training_roc_auc",
        "roc_auc_generalisation_gap",
        "transformed_features",
        "fit_seconds",
        "prediction_seconds",
    ]

    if not np.isfinite(
        result.fold_metrics[diagnostic_columns]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError("Invalid training diagnostics.")

    effective = result.configuration[
        "effective_fold_parameters"
    ]

    if len(effective) != N_CV_SPLITS:
        raise ValueError("Incomplete parameter metadata.")

    for fold_number, (train_idx, _) in enumerate(
        folds,
        start=1,
    ):

        details = effective[fold_number - 1]

        if details["fold"] != fold_number:
            raise ValueError("Incorrect fold metadata.")

        expected_weight = (
            calculate_positive_class_weight(
                y.iloc[train_idx]
            )
            if configuration["class_weight"] == "balanced"
            else 1.0
        )

        actual_weight = details[
            "parameters"
        ]["scale_pos_weight"]

        np.testing.assert_allclose(
            actual_weight,
            expected_weight,
            rtol=1e-12,
            atol=1e-12,
        )

        for parameter in [
            "max_depth",
            "n_estimators",
            "learning_rate",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "gamma",
        ]:

            np.testing.assert_allclose(
                details["parameters"][parameter],
                parameters[parameter],
            )

    recalculated = evaluate_probabilities(
        result.oof_predictions[TARGET],
        result.oof_predictions[
            "predicted_probability"
        ],
    )

    for metric, value in recalculated.items():

        np.testing.assert_allclose(
            result.pooled_metrics[metric],
            value,
            rtol=1e-9,
            atol=1e-12,
        )

    if result.calibration["customers"].sum() != len(y):
        raise ValueError("Incomplete calibration coverage.")


# --------------------------------------------------
# Reference reproducibility
# --------------------------------------------------


def verify_reference_configuration(
    result,
    configuration,
    baseline_folds,
    baseline_predictions,
):
    """Reproduce the original three unweighted XGBoost models."""

    if configuration["profile"] != "reference":
        return False

    if configuration["class_weight"] != "none":
        return False

    reference_name = (
        f"xgboost_{result.specification}_baseline"
    )

    reference = (
        baseline_folds.loc[
            baseline_folds["model"].eq(reference_name)
        ]
        .set_index("fold")
        .sort_index()
    )

    current = (
        result.fold_metrics
        .set_index("fold")
        .sort_index()
    )

    if not current.index.equals(reference.index):
        raise ValueError("Reference fold assignments differ.")

    for metric in COMPARISON_METRICS:

        np.testing.assert_allclose(
            current[metric],
            reference[metric],
            rtol=1e-6,
            atol=1e-8,
            err_msg=f"{reference_name}: {metric}",
        )

    reference_predictions = (
        baseline_predictions.loc[
            baseline_predictions["model"].eq(
                reference_name
            )
        ]
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    current_predictions = (
        result.oof_predictions
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    np.testing.assert_array_equal(
        current_predictions[ID_COLUMN],
        reference_predictions[ID_COLUMN],
    )

    np.testing.assert_allclose(
        current_predictions["predicted_probability"],
        reference_predictions["predicted_probability"],
        rtol=1e-6,
        atol=1e-8,
    )

    return True


# --------------------------------------------------
# Performance summary
# --------------------------------------------------


def create_search_result(
    result,
    configuration,
    baseline_leaderboard,
    reference_reproduced,
):

    row = summarise_model_result(result)

    row["profile"] = configuration["profile"]

    row["class_weight"] = configuration[
        "class_weight"
    ]

    row.update(
        BOOSTING_PROFILES[configuration["profile"]]
    )

    row["reference_reproduced"] = reference_reproduced

    effective_weights = [
        item["parameters"]["scale_pos_weight"]
        for item in result.configuration[
            "effective_fold_parameters"
        ]
    ]

    row["mean_scale_pos_weight"] = float(
        np.mean(effective_weights)
    )

    row["minimum_scale_pos_weight"] = float(
        np.min(effective_weights)
    )

    row["maximum_scale_pos_weight"] = float(
        np.max(effective_weights)
    )

    reference_name = (
        f"xgboost_{result.specification}_baseline"
    )

    reference = baseline_leaderboard.loc[
        baseline_leaderboard["model"].eq(reference_name)
    ].iloc[0]

    row["reference_model"] = reference_name

    row["roc_auc_gain_vs_reference"] = (
        row["mean_roc_auc"]
        - reference["mean_roc_auc"]
    )

    row["ap_gain_vs_reference"] = (
        row["mean_average_precision"]
        - reference["mean_average_precision"]
    )

    row["brier_improvement_vs_reference"] = (
        reference["pooled_brier_score"]
        - row["pooled_brier_score"]
    )

    row["generalisation_gap_reduction"] = (
        reference["mean_generalisation_gap"]
        - row["mean_generalisation_gap"]
    )

    dummy_brier = baseline_leaderboard.loc[
        baseline_leaderboard["model"].eq("dummy_prior"),
        "pooled_brier_score",
    ].iloc[0]

    row["pooled_brier_skill_score"] = (
        1 - row["pooled_brier_score"] / dummy_brier
    )

    return row


# --------------------------------------------------
# Candidate selection
# --------------------------------------------------


def select_candidate_roles(ranked):

    unweighted = ranked.loc[
        ranked["class_weight"].eq("none")
    ]

    reduced = ranked.loc[
        ranked["specification"].eq("reduced")
    ]

    candidates = [
        (
            "best_discrimination",
            ranked.iloc[0],
        ),
        (
            "best_unweighted",
            unweighted.iloc[0],
        ),
        (
            "best_reduced",
            reduced.iloc[0],
        ),
        (
            "best_probability_quality",
            ranked.loc[
                ranked["pooled_brier_score"].idxmin()
            ],
        ),
    ]

    records = []

    for role, candidate in candidates:

        records.append({
            "selection_role": role,
            "model": candidate["model"],
            "specification": candidate["specification"],
            "profile": candidate["profile"],
            "class_weight": candidate["class_weight"],
            "max_depth": candidate["max_depth"],
            "n_estimators": candidate["n_estimators"],
            "learning_rate": candidate["learning_rate"],
            "mean_roc_auc": candidate["mean_roc_auc"],
            "mean_average_precision": (
                candidate["mean_average_precision"]
            ),
            "pooled_brier_score": (
                candidate["pooled_brier_score"]
            ),
            "mean_generalisation_gap": (
                candidate["mean_generalisation_gap"]
            ),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Boosting profile summaries
# --------------------------------------------------


def create_profile_summary(ranked):
    """Summarise structured boosting profiles."""

    records = []

    for profile, subset in ranked.groupby(
        "profile",
        sort=False,
    ):

        leader = subset.sort_values(
            ["mean_roc_auc", "mean_average_precision"],
            ascending=False,
        ).iloc[0]

        unweighted = subset.loc[
            subset["class_weight"].eq("none")
        ]

        records.append({
            "profile": profile,
            "configurations": len(subset),
            "max_depth": leader["max_depth"],
            "n_estimators": leader["n_estimators"],
            "learning_rate": leader["learning_rate"],
            "mean_candidate_roc_auc": (
                subset["mean_roc_auc"].mean()
            ),
            "best_candidate_roc_auc": (
                subset["mean_roc_auc"].max()
            ),
            "best_unweighted_roc_auc": (
                unweighted["mean_roc_auc"].max()
            ),
            "lowest_unweighted_brier_score": (
                unweighted["pooled_brier_score"].min()
            ),
            "mean_candidate_generalisation_gap": (
                subset["mean_generalisation_gap"].mean()
            ),
            "best_model": leader["model"],
        })

    return pd.DataFrame(records).sort_values(
        "best_candidate_roc_auc",
        ascending=False,
    ).reset_index(drop=True)


def create_specification_summary(ranked):

    records = []

    for (specification, weighting), subset in (
        ranked.groupby(
            ["specification", "class_weight"],
            sort=False,
        )
    ):

        leader = subset.sort_values(
            ["mean_roc_auc", "mean_average_precision"],
            ascending=False,
        ).iloc[0]

        probability_leader = subset.loc[
            subset["pooled_brier_score"].idxmin()
        ]

        records.append({
            "specification": specification,
            "class_weight": weighting,
            "best_auc_profile": leader["profile"],
            "best_mean_roc_auc": leader["mean_roc_auc"],
            "roc_auc_gain_vs_reference": (
                leader["roc_auc_gain_vs_reference"]
            ),
            "mean_generalisation_gap": (
                leader["mean_generalisation_gap"]
            ),
            "best_brier_profile": (
                probability_leader["profile"]
            ),
            "lowest_pooled_brier_score": (
                probability_leader["pooled_brier_score"]
            ),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Paired performance comparisons
# --------------------------------------------------


def create_paired_comparisons(
    ranked,
    fold_metrics,
    baseline_folds,
):
    """Compare group leaders against two reference models."""

    records = []

    leaders = ranked.groupby(
        ["specification", "class_weight"],
        sort=False,
    ).head(1)

    for candidate in leaders.to_dict("records"):

        current = (
            fold_metrics.loc[
                fold_metrics["model"].eq(
                    candidate["model"]
                )
            ]
            .set_index("fold")
            .sort_index()
        )

        specification = candidate["specification"]

        weighting = candidate["class_weight"]

        baseline_name = candidate["reference_model"]

        matched_reference_name = create_model_name(
            specification,
            "reference",
            weighting,
        )

        references = [
            (
                "original_unweighted_baseline",
                baseline_folds,
                baseline_name,
            ),
            (
                "weight_matched_reference",
                fold_metrics,
                matched_reference_name,
            ),
        ]

        for reference_type, frame, reference_name in references:

            reference = (
                frame.loc[
                    frame["model"].eq(reference_name)
                ]
                .set_index("fold")
                .sort_index()
            )

            if not current.index.equals(reference.index):
                raise ValueError("Paired fold assignments differ.")

            if len(current) != N_CV_SPLITS:
                raise ValueError("Incomplete paired comparison.")

            for metric in COMPARISON_METRICS:

                difference = (
                    current[metric] - reference[metric]
                )

                improvement = (
                    -difference
                    if metric in [
                        "brier_score",
                        "log_loss",
                        "expected_calibration_error",
                    ]
                    else difference
                )

                records.append({
                    "model": candidate["model"],
                    "reference": reference_name,
                    "reference_type": reference_type,
                    "specification": specification,
                    "class_weight": weighting,
                    "profile": candidate["profile"],
                    "metric": metric,
                    "mean_difference": float(
                        difference.mean()
                    ),
                    "std_difference": float(
                        difference.std(ddof=1)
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
# Matched class weighting comparison
# --------------------------------------------------


def create_weighting_comparison(ranked):
    """Isolate weighting changes within identical profiles."""

    records = []

    for (specification, profile), subset in (
        ranked.groupby(
            ["specification", "profile"],
            sort=False,
        )
    ):

        if len(subset) != 2:
            raise ValueError("Incomplete weighting pair.")

        unweighted = subset.loc[
            subset["class_weight"].eq("none")
        ].iloc[0]

        balanced = subset.loc[
            subset["class_weight"].eq("balanced")
        ].iloc[0]

        record = {
            "specification": specification,
            "profile": profile,
            "unweighted_model": unweighted["model"],
            "balanced_model": balanced["model"],
        }

        for metric in [
            "mean_roc_auc",
            "mean_average_precision",
            "mean_recall",
            "mean_specificity",
            "mean_f1",
            "pooled_brier_score",
            "mean_generalisation_gap",
            "mean_predicted_probability",
        ]:

            record[f"unweighted_{metric}"] = (
                unweighted[metric]
            )

            record[f"balanced_{metric}"] = (
                balanced[metric]
            )

            record[f"difference_{metric}"] = (
                balanced[metric] - unweighted[metric]
            )

        records.append(record)

    return pd.DataFrame(records)


# --------------------------------------------------
# Reproducibility metadata
# --------------------------------------------------


def create_search_metadata(
    grid,
    ranked,
    selections,
    results,
    exported_files,
):

    return {
        "model_family": "xgboost",
        "search_method": "structured_profile_grid",
        "primary_metric": "mean_roc_auc",
        "secondary_metric": "mean_average_precision",
        "random_state": RANDOM_STATE,
        "validation_folds": N_CV_SPLITS,
        "configurations": len(grid),
        "model_fits": len(grid) * N_CV_SPLITS,
        "search_space": {
            "specification": SPECIFICATIONS,
            "profiles": BOOSTING_PROFILES,
            "class_weight": WEIGHTING_OPTIONS,
        },
        "base_parameters": XGB_PARAMETERS,
        "balanced_weighting_method": (
            "Training-fold negative-to-positive class ratio"
        ),
        "selected_candidates": (
            selections.to_dict("records")
        ),
        "candidate_configurations": {
            name: result.configuration
            for name, result in results.items()
        },
        "best_model": ranked.iloc[0]["model"],
        "partition_lock_sha256": calculate_sha256(
            TABLE_DIR / "partition_lock.json"
        ),
        "cv_lock_sha256": calculate_sha256(
            TABLE_DIR / "cv_lock.json"
        ),
        "baseline_metadata_sha256": calculate_sha256(
            TABLE_DIR / "ml_baseline_metadata.json"
        ),
        "logistic_tuning_metadata_sha256": calculate_sha256(
            TABLE_DIR / "logistic_tuning_metadata.json"
        ),
        "random_forest_tuning_metadata_sha256": (
            calculate_sha256(
                TABLE_DIR
                / "random_forest_tuning_metadata.json"
            )
        ),
        "protected_test_records_used": 0,
        "outputs": {
            path.relative_to(PROJECT_ROOT).as_posix(): {
                "sha256": calculate_sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in exported_files
        },
    }


# --------------------------------------------------
# Main optimisation experiment
# --------------------------------------------------


def main():

    start = time.perf_counter()

    print("\n=== XGBOOST OPTIMISATION ===")

    verify_ml_baseline_integrity()

    logistic_results = verify_previous_tuning(
        "logistic"
    )

    forest_results = verify_previous_tuning(
        "random_forest"
    )

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X, y, groups, audit
    )

    baseline_leaderboard = pd.read_csv(
        TABLE_DIR / "ml_baseline_leaderboard.csv"
    )

    baseline_folds = pd.read_csv(
        TABLE_DIR / "ml_baseline_all_fold_metrics.csv"
    )

    baseline_predictions = pd.read_csv(
        PREDICTION_DIR
        / "ml_baseline_predictions_long.csv",
        dtype={"profile_group": "uint64"},
    )

    grid = create_search_grid()

    print(f"Development records: {len(X):,}")
    print(f"Validation folds: {len(folds)}")
    print(f"Feature specifications: {SPECIFICATIONS}")
    print(f"Boosting profiles: {len(BOOSTING_PROFILES)}")
    print(f"Weighting options: {WEIGHTING_OPTIONS}")
    print(f"Search configurations: {len(grid)}")
    print(f"Planned model fits: {len(grid) * len(folds)}")

    print("\n=== BOOSTING PROFILE CONFIGURATIONS ===")

    profile_frame = (
        pd.DataFrame.from_dict(
            BOOSTING_PROFILES,
            orient="index",
        )
        .rename_axis("profile")
        .reset_index()
    )

    print(profile_frame.to_string(index=False))

    results = {}

    search_records = []

    fold_frames = []

    prediction_frames = []

    reproduced_references = 0

    print("\n=== HYPERPARAMETER SEARCH ===")

    for index, configuration in enumerate(
        grid,
        start=1,
    ):

        model_name = configuration["model"]

        print(
            f"\n[{index:02d}/{len(grid)}] "
            f"{model_name}",
            flush=True,
        )

        parameters = resolve_parameters(
            configuration
        )

        fold_factory = (
            balanced_fold_parameters
            if configuration["class_weight"] == "balanced"
            else None
        )

        result = run_model_cv(
            X=X,
            y=y,
            groups=groups,
            audit=audit,
            folds=folds,
            model_family="xgboost",
            specification=configuration["specification"],
            model_name=model_name,
            parameters=parameters,
            fold_parameter_factory=fold_factory,
            verbose=False,
        )

        verify_candidate_result(
            result,
            configuration,
            y,
            audit,
            folds,
        )

        reproduced = verify_reference_configuration(
            result,
            configuration,
            baseline_folds,
            baseline_predictions,
        )

        reproduced_references += int(reproduced)

        row = create_search_result(
            result,
            configuration,
            baseline_leaderboard,
            reproduced,
        )

        results[model_name] = result

        search_records.append(row)

        fold_frame = result.fold_metrics.copy()

        fold_frame["profile"] = configuration["profile"]

        fold_frame["class_weight"] = (
            configuration["class_weight"]
        )

        for parameter, value in (
            BOOSTING_PROFILES[
                configuration["profile"]
            ].items()
        ):

            fold_frame[parameter] = value

        fold_frame["scale_pos_weight"] = [
            item["parameters"]["scale_pos_weight"]
            for item in result.configuration[
                "effective_fold_parameters"
            ]
        ]

        fold_frames.append(fold_frame)

        prediction_frames.append(
            result.oof_predictions
        )

        print(
            f"AUC={row['mean_roc_auc']:.6f} | "
            f"AP={row['mean_average_precision']:.6f} | "
            f"Brier={row['pooled_brier_score']:.6f} | "
            f"Gap={row['mean_generalisation_gap']:.6f} | "
            f"Fit={row['total_fit_seconds']:.2f}s",
            flush=True,
        )

        if reproduced:
            print("Reference baseline reconciliation: PASSED")

    # --------------------------------------------------
    # Consolidate and validate search results
    # --------------------------------------------------

    ranked = rank_search_results(
        pd.DataFrame(search_records)
    )

    combined_folds = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    combined_predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    expected_fits = (
        EXPECTED_CONFIGURATIONS * N_CV_SPLITS
    )

    expected_predictions = (
        EXPECTED_CONFIGURATIONS * len(X)
    )

    if len(ranked) != EXPECTED_CONFIGURATIONS:
        raise ValueError("Incomplete hyperparameter search.")

    if len(combined_folds) != expected_fits:
        raise ValueError("Incorrect model-fold count.")

    if len(combined_predictions) != expected_predictions:
        raise ValueError("Incorrect prediction record count.")

    if combined_folds.duplicated(
        ["model", "fold"]
    ).any():

        raise ValueError("Duplicate model-fold results.")

    if combined_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError("Duplicate customer-model pairs.")

    if combined_predictions.isna().any().any():
        raise ValueError("Missing model predictions.")

    if not combined_predictions.groupby(
        "model"
    ).size().eq(len(X)).all():

        raise ValueError("Incomplete prediction coverage.")

    if reproduced_references != 3:
        raise ValueError("Incomplete baseline reproducibility.")

    selections = select_candidate_roles(ranked)

    profile_summary = create_profile_summary(ranked)

    specification_summary = (
        create_specification_summary(ranked)
    )

    paired = create_paired_comparisons(
        ranked,
        combined_folds,
        baseline_folds,
    )

    weighting = create_weighting_comparison(ranked)

    if len(profile_summary) != 8:
        raise ValueError("Incorrect profile summary size.")

    if len(specification_summary) != 6:
        raise ValueError("Incorrect specification summary.")

    if len(paired) != 144:
        raise ValueError("Incorrect paired comparison count.")

    if len(weighting) != 24:
        raise ValueError("Incorrect weighting comparison count.")

    # --------------------------------------------------
    # Export aggregate optimisation results
    # --------------------------------------------------

    output_frames = {
        TABLE_DIR / "xgboost_tuning_results.csv":
            ranked,

        TABLE_DIR / "xgboost_tuning_fold_metrics.csv":
            combined_folds,

        TABLE_DIR / "xgboost_tuning_selected_candidates.csv":
            selections,

        TABLE_DIR / "xgboost_profile_summary.csv":
            profile_summary,

        TABLE_DIR / "xgboost_specification_summary.csv":
            specification_summary,

        TABLE_DIR / "xgboost_tuning_paired_comparison.csv":
            paired,

        TABLE_DIR / "xgboost_weighting_comparison.csv":
            weighting,

        PREDICTION_DIR / "xgboost_tuning_predictions.csv":
            combined_predictions,
    }

    exported_files = []

    for path, frame in output_frames.items():

        frame.to_csv(path, index=False)

        exported_files.append(path)

    selected_names = (
        selections["model"].unique().tolist()
    )

    for model_name in selected_names:

        exported_files.extend(
            export_selected_candidate(
                results[model_name]
            )
        )

    metadata = create_search_metadata(
        grid,
        ranked,
        selections,
        results,
        exported_files,
    )

    metadata_path = (
        TABLE_DIR / "xgboost_tuning_metadata.json"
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
    # Display optimisation results
    # --------------------------------------------------

    print("\n=== TOP 15 XGBOOST CONFIGURATIONS ===")

    print(
        ranked[
            [
                "rank",
                "specification",
                "profile",
                "class_weight",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
                "mean_generalisation_gap",
            ]
        ].head(15).round(6).to_string(index=False)
    )

    print("\n=== BOOSTING PROFILE SENSITIVITY ===")

    print(
        profile_summary.round(6)
        .to_string(index=False)
    )

    print("\n=== SPECIFICATION SENSITIVITY ===")

    print(
        specification_summary.round(6)
        .to_string(index=False)
    )

    print("\n=== SELECTED CANDIDATES ===")

    print(
        selections.round(6)
        .to_string(index=False)
    )

    print("\n=== PAIRED WEIGHT-MATCHED COMPARISONS ===")

    print(
        paired.loc[
            paired["reference_type"].eq(
                "weight_matched_reference"
            )
            & paired["metric"].isin([
                "roc_auc",
                "average_precision",
                "brier_score",
                "log_loss",
            ]),
            [
                "specification",
                "class_weight",
                "profile",
                "metric",
                "mean_difference",
                "folds_improved",
                "folds_worsened",
                "folds_tied",
            ],
        ].round(6).to_string(index=False)
    )

    print("\n=== CLASS WEIGHTING EFFECTS ===")

    print(
        weighting[
            [
                "specification",
                "profile",
                "difference_mean_roc_auc",
                "difference_mean_average_precision",
                "difference_mean_recall",
                "difference_mean_specificity",
                "difference_pooled_brier_score",
            ]
        ].round(6).to_string(index=False)
    )

    # --------------------------------------------------
    # Compare the leading model with previous benchmarks
    # --------------------------------------------------

    leader = ranked.iloc[0]

    best_baseline = baseline_leaderboard.loc[
        baseline_leaderboard["family"].eq("xgboost"),
        "mean_roc_auc",
    ].max()

    best_logistic = logistic_results[
        "mean_roc_auc"
    ].max()

    best_forest = forest_results[
        "mean_roc_auc"
    ].max()

    print("\n=== OPTIMISED XGBOOST LEADER ===")

    print(f"Model: {leader['model']}")
    print(f"Specification: {leader['specification']}")
    print(f"Boosting profile: {leader['profile']}")
    print(f"Class weighting: {leader['class_weight']}")

    print("\nSelected hyperparameters:")

    for parameter, value in (
        BOOSTING_PROFILES[leader["profile"]].items()
    ):

        print(f"{parameter}: {value}")

    print(
        f"\nMean training ROC-AUC: "
        f"{leader['mean_training_roc_auc']:.6f}"
    )

    print(
        f"Mean validation ROC-AUC: "
        f"{leader['mean_roc_auc']:.6f}"
    )

    print(
        f"Mean average precision: "
        f"{leader['mean_average_precision']:.6f}"
    )

    print(
        f"Pooled Brier score: "
        f"{leader['pooled_brier_score']:.6f}"
    )

    print(
        f"Mean generalisation gap: "
        f"{leader['mean_generalisation_gap']:.6f}"
    )

    print(
        f"Pooled Brier skill score: "
        f"{leader['pooled_brier_skill_score']:.6f}"
    )

    print(
        f"ROC-AUC gain vs best XGBoost baseline: "
        f"{leader['mean_roc_auc'] - best_baseline:.6f}"
    )

    print(
        f"ROC-AUC difference vs optimised logistic: "
        f"{leader['mean_roc_auc'] - best_logistic:.6f}"
    )

    print(
        f"ROC-AUC difference vs optimised Random Forest: "
        f"{leader['mean_roc_auc'] - best_forest:.6f}"
    )

    print("\n=== EXPORTED FILES ===")

    for path in [
        *exported_files,
        metadata_path,
    ]:

        print(path.relative_to(PROJECT_ROOT))

    elapsed = time.perf_counter() - start

    total_rounds = int(
        combined_folds["boosting_rounds"].sum()
    )

    expected_rounds = (
        sum(
            profile["n_estimators"]
            for profile in BOOSTING_PROFILES.values()
        )
        * len(SPECIFICATIONS)
        * len(WEIGHTING_OPTIONS)
        * N_CV_SPLITS
    )

    if total_rounds != expected_rounds:
        raise ValueError("Incorrect total boosting rounds.")

    print("\n=== XGBOOST OPTIMISATION SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Baseline integrity: PASSED")
    print("Previous optimisation integrity: PASSED")
    print(f"Configurations evaluated: {len(ranked)}")
    print(f"Models fitted: {len(combined_folds)}")
    print(f"Total boosting rounds: {total_rounds:,}")

    print(
        f"Out-of-fold predictions: "
        f"{len(combined_predictions):,}"
    )

    print(
        f"Reference configurations reproduced: "
        f"{reproduced_references}/3"
    )

    print("Validation coverage per model: 100%")
    print("Missing predictions: 0")
    print("Duplicate customer-model pairs: 0")
    print("Metric reconciliation: PASSED")
    print("Boosting diagnostics: PASSED")
    print("Training-only class weights: VERIFIED")
    print(f"Paired comparison records: {len(paired)}")
    print(f"Weighting comparison records: {len(weighting)}")
    print(f"Candidate selection roles: {len(selections)}")

    print(
        f"Unique retained candidates: "
        f"{len(selected_names)}"
    )

    print("Final fitted models saved: 0")
    print("Protected test records used for modelling: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("XGBoost optimisation: PASSED")


if __name__ == "__main__":
    main()
