
"""Random Forest hyperparameter optimisation for credit risk."""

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
)

from src.compare_features import (
    verify_prediction_alignment,
    COMPARISON_METRICS,
)

from src.consolidate_predictions import (
    calculate_sha256,
)

from src.baseline_xgboost import (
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

MAX_DEPTH_VALUES = [
    4,
    8,
    12,
]

MIN_LEAF_VALUES = [
    5,
    20,
]

CLASS_WEIGHTS = [
    None,
    "balanced",
]

FIXED_PARAMETERS = {
    "n_estimators": 300,
    "criterion": "gini",
    "min_samples_split": 2,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

EXPECTED_CONFIGURATIONS = (
    len(SPECIFICATIONS)
    * len(MAX_DEPTH_VALUES)
    * len(MIN_LEAF_VALUES)
    * len(CLASS_WEIGHTS)
)


# --------------------------------------------------
# Search configuration
# --------------------------------------------------


def create_model_name(
    specification,
    max_depth,
    min_samples_leaf,
    class_weight,
):
    """Construct a unique Random Forest identifier."""

    weighting = (
        "unweighted"
        if class_weight is None
        else "balanced"
    )

    return (
        f"random_forest_{specification}_"
        f"{weighting}_"
        f"d_{max_depth}_"
        f"leaf_{min_samples_leaf}"
    )


def create_search_grid():
    """Generate the predetermined Random Forest search space."""

    configurations = []

    for specification, depth, leaf, weighting in product(
        SPECIFICATIONS,
        MAX_DEPTH_VALUES,
        MIN_LEAF_VALUES,
        CLASS_WEIGHTS,
    ):

        configurations.append({
            "model": create_model_name(
                specification,
                depth,
                leaf,
                weighting,
            ),
            "specification": specification,
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "class_weight": weighting,
        })

    names = [
        item["model"]
        for item in configurations
    ]

    if len(names) != EXPECTED_CONFIGURATIONS:
        raise ValueError(
            "Incorrect search grid size."
        )

    if len(names) != len(set(names)):
        raise ValueError(
            "Duplicate search configurations."
        )

    return configurations


def resolve_parameters(configuration):
    """Combine fixed and candidate-specific hyperparameters."""

    return {
        **FIXED_PARAMETERS,
        "max_depth": configuration["max_depth"],
        "min_samples_leaf": (
            configuration["min_samples_leaf"]
        ),
        "class_weight": configuration["class_weight"],
    }


# --------------------------------------------------
# Candidate result verification
# --------------------------------------------------


def verify_candidate_result(
    result,
    configuration,
    y,
    audit,
    folds,
):
    """Verify predictions and tree complexity restrictions."""

    if result.model_family != "random_forest":
        raise ValueError("Incorrect model family.")

    if len(result.fold_metrics) != N_CV_SPLITS:
        raise ValueError(
            "Incorrect candidate fold count."
        )

    verify_prediction_alignment(
        result.oof_predictions,
        y,
        audit,
        folds,
    )

    fold_metrics = result.fold_metrics

    if not fold_metrics["fitted_trees"].eq(
        FIXED_PARAMETERS["n_estimators"]
    ).all():

        raise ValueError(
            "Unexpected fitted tree count."
        )

    diagnostic_columns = [
        "fitted_trees",
        "mean_tree_depth",
        "mean_tree_leaves",
        "training_roc_auc",
        "roc_auc_generalisation_gap",
        "fit_seconds",
    ]

    if not np.isfinite(
        fold_metrics[diagnostic_columns]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid tree diagnostics."
        )

    if fold_metrics["mean_tree_depth"].gt(
        configuration["max_depth"] + 1e-10
    ).any():

        raise ValueError(
            "Mean tree depth exceeds configured maximum."
        )

    maximum_leaves = (
        2 ** configuration["max_depth"]
    )

    if fold_metrics["mean_tree_leaves"].gt(
        maximum_leaves + 1e-10
    ).any():

        raise ValueError(
            "Mean tree leaf count exceeds depth bound."
        )

    if not fold_metrics["mean_tree_leaves"].ge(1).all():

        raise ValueError(
            "Invalid tree leaf count."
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
# Candidate performance summary
# --------------------------------------------------


def create_search_result(
    result,
    configuration,
    baseline_leaderboard,
):
    """Compare tuned Random Forest with its unrestricted baseline."""

    row = summarise_model_result(
        result
    )

    row["max_depth"] = configuration["max_depth"]

    row["min_samples_leaf"] = configuration[
        "min_samples_leaf"
    ]

    row["class_weight"] = (
        "none"
        if configuration["class_weight"] is None
        else configuration["class_weight"]
    )

    row["n_estimators"] = FIXED_PARAMETERS[
        "n_estimators"
    ]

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

    reference_name = (
        f"random_forest_"
        f"{result.specification}_baseline"
    )

    reference = baseline_leaderboard.loc[
        baseline_leaderboard["model"].eq(
            reference_name
        )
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
        baseline_leaderboard["model"].eq(
            "dummy_prior"
        ),
        "pooled_brier_score",
    ].iloc[0]

    row["pooled_brier_skill_score"] = (
        1
        - row["pooled_brier_score"]
        / dummy_brier
    )

    return row


# --------------------------------------------------
# Candidate selection
# --------------------------------------------------


def select_candidate_roles(ranked):
    """Retain complementary Random Forest candidates."""

    unweighted = ranked.loc[
        ranked["class_weight"].eq("none")
    ]

    reduced = ranked.loc[
        ranked["specification"].eq("reduced")
    ]

    selections = [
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

    for role, candidate in selections:

        records.append({
            "selection_role": role,
            "model": candidate["model"],
            "specification": candidate["specification"],
            "max_depth": candidate["max_depth"],
            "min_samples_leaf": (
                candidate["min_samples_leaf"]
            ),
            "class_weight": candidate["class_weight"],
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
# Complexity sensitivity
# --------------------------------------------------


def create_complexity_summary(ranked):
    """Summarise the best model in each specification-weight group."""

    records = []

    for (specification, weighting), subset in (
        ranked.groupby(
            ["specification", "class_weight"],
            sort=False,
        )
    ):

        best_auc = subset.sort_values(
            [
                "mean_roc_auc",
                "mean_average_precision",
            ],
            ascending=False,
        ).iloc[0]

        best_brier = subset.loc[
            subset["pooled_brier_score"].idxmin()
        ]

        records.append({
            "specification": specification,
            "class_weight": weighting,
            "best_auc_max_depth": (
                best_auc["max_depth"]
            ),
            "best_auc_min_samples_leaf": (
                best_auc["min_samples_leaf"]
            ),
            "best_mean_roc_auc": (
                best_auc["mean_roc_auc"]
            ),
            "roc_auc_gain_vs_reference": (
                best_auc["roc_auc_gain_vs_reference"]
            ),
            "mean_generalisation_gap": (
                best_auc["mean_generalisation_gap"]
            ),
            "generalisation_gap_reduction": (
                best_auc["generalisation_gap_reduction"]
            ),
            "best_brier_max_depth": (
                best_brier["max_depth"]
            ),
            "best_brier_min_samples_leaf": (
                best_brier["min_samples_leaf"]
            ),
            "lowest_pooled_brier_score": (
                best_brier["pooled_brier_score"]
            ),
        })

    return pd.DataFrame(records)


def create_hyperparameter_summary(ranked):
    """Report descriptive performance by searched parameter."""

    records = []

    for parameter in [
        "max_depth",
        "min_samples_leaf",
        "class_weight",
        "specification",
    ]:

        for value, subset in ranked.groupby(
            parameter,
            sort=False,
        ):

            leader = subset.loc[
                subset["mean_roc_auc"].idxmax()
            ]

            records.append({
                "hyperparameter": parameter,
                "value": str(value),
                "configurations": len(subset),
                "mean_candidate_roc_auc": float(
                    subset["mean_roc_auc"].mean()
                ),
                "best_candidate_roc_auc": float(
                    subset["mean_roc_auc"].max()
                ),
                "mean_candidate_average_precision": float(
                    subset["mean_average_precision"].mean()
                ),
                "mean_candidate_brier_score": float(
                    subset["pooled_brier_score"].mean()
                ),
                "mean_candidate_generalisation_gap": float(
                    subset["mean_generalisation_gap"].mean()
                ),
                "best_model": leader["model"],
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# Paired comparisons with unrestricted baselines
# --------------------------------------------------


def create_paired_tuning_comparison(
    ranked,
    fold_metrics,
    baseline_folds,
):
    """Compare each group leader with its original Random Forest."""

    records = []

    leaders = (
        ranked.groupby(
            ["specification", "class_weight"],
            sort=False,
        )
        .head(1)
    )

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

        reference = (
            baseline_folds.loc[
                baseline_folds["model"].eq(
                    candidate["reference_model"]
                )
            ]
            .set_index("fold")
            .sort_index()
        )

        if not current.index.equals(
            reference.index
        ):

            raise ValueError(
                "Paired fold assignments differ."
            )

        if len(current) != N_CV_SPLITS:

            raise ValueError(
                "Incomplete paired fold comparison."
            )

        for metric in COMPARISON_METRICS:

            differences = (
                current[metric] - reference[metric]
            )

            improvement = (
                -differences
                if metric in [
                    "brier_score",
                    "log_loss",
                    "expected_calibration_error",
                ]
                else differences
            )

            records.append({
                "model": candidate["model"],
                "reference": candidate["reference_model"],
                "specification": candidate["specification"],
                "class_weight": candidate["class_weight"],
                "max_depth": candidate["max_depth"],
                "min_samples_leaf": (
                    candidate["min_samples_leaf"]
                ),
                "metric": metric,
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
# Reproducibility metadata
# --------------------------------------------------


def create_search_metadata(
    grid,
    ranked,
    selections,
    results,
    exported_files,
):
    """Record complete search settings and output checksums."""

    return {
        "model_family": "random_forest",
        "search_method": "exhaustive_targeted_grid",
        "primary_metric": "mean_roc_auc",
        "secondary_metric": "mean_average_precision",
        "random_state": RANDOM_STATE,
        "validation_folds": N_CV_SPLITS,
        "configurations": len(grid),
        "model_fits": len(grid) * N_CV_SPLITS,
        "total_trees": (
            len(grid)
            * N_CV_SPLITS
            * FIXED_PARAMETERS["n_estimators"]
        ),
        "search_space": {
            "specification": SPECIFICATIONS,
            "max_depth": MAX_DEPTH_VALUES,
            "min_samples_leaf": MIN_LEAF_VALUES,
            "class_weight": CLASS_WEIGHTS,
        },
        "fixed_parameters": FIXED_PARAMETERS,
        "selected_candidates": (
            selections.to_dict("records")
        ),
        "candidate_configurations": {
            name: result.configuration
            for name, result in results.items()
        },
        "best_model": ranked.iloc[0]["model"],
        "reference_models": (
            "Unrestricted unweighted Random Forest baselines"
        ),
        "partition_lock_sha256": calculate_sha256(
            TABLE_DIR / "partition_lock.json"
        ),
        "cv_lock_sha256": calculate_sha256(
            TABLE_DIR / "cv_lock.json"
        ),
        "baseline_metadata_sha256": calculate_sha256(
            TABLE_DIR / "ml_baseline_metadata.json"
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

    print("\n=== RANDOM FOREST OPTIMISATION ===")

    verify_ml_baseline_integrity()

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    baseline_leaderboard = pd.read_csv(
        TABLE_DIR / "ml_baseline_leaderboard.csv"
    )

    baseline_folds = pd.read_csv(
        TABLE_DIR / "ml_baseline_all_fold_metrics.csv"
    )

    logistic_results = pd.read_csv(
        TABLE_DIR / "logistic_tuning_results.csv"
    )

    logistic_metadata = json.loads(
        (
            TABLE_DIR
            / "logistic_tuning_metadata.json"
        ).read_text(encoding="utf-8")
    )

    logistic_path = (
        TABLE_DIR / "logistic_tuning_results.csv"
    )

    logistic_key = (
        logistic_path.relative_to(PROJECT_ROOT)
        .as_posix()
    )

    expected_hash = logistic_metadata[
        "outputs"
    ][logistic_key]["sha256"]

    if calculate_sha256(logistic_path) != expected_hash:

        raise ValueError(
            "Logistic tuning result checksum mismatch."
        )

    if logistic_metadata["cv_lock_sha256"] != (
        calculate_sha256(
            TABLE_DIR / "cv_lock.json"
        )
    ):

        raise ValueError(
            "Logistic validation lock mismatch."
        )

    if logistic_metadata["partition_lock_sha256"] != (
        calculate_sha256(
            TABLE_DIR / "partition_lock.json"
        )
    ):

        raise ValueError(
            "Logistic partition lock mismatch."
        )

    grid = create_search_grid()

    print("Logistic optimisation benchmark: VERIFIED")
    print(f"Development records: {len(X):,}")
    print(f"Validation folds: {len(folds)}")
    print(f"Feature specifications: {SPECIFICATIONS}")
    print(f"Maximum depths: {MAX_DEPTH_VALUES}")
    print(f"Minimum leaf sizes: {MIN_LEAF_VALUES}")
    print(f"Class weighting options: {CLASS_WEIGHTS}")
    print(f"Trees per model: {FIXED_PARAMETERS['n_estimators']}")
    print(f"Search configurations: {len(grid)}")
    print(f"Planned model fits: {len(grid) * len(folds)}")

    results = {}

    search_records = []

    fold_frames = []

    prediction_frames = []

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

        result = run_model_cv(
            X=X,
            y=y,
            groups=groups,
            audit=audit,
            folds=folds,
            model_family="random_forest",
            specification=configuration["specification"],
            model_name=model_name,
            parameters=parameters,
            verbose=False,
        )

        verify_candidate_result(
            result,
            configuration,
            y,
            audit,
            folds,
        )

        row = create_search_result(
            result,
            configuration,
            baseline_leaderboard,
        )

        results[model_name] = result

        search_records.append(row)

        fold_frame = result.fold_metrics.copy()

        fold_frame["max_depth"] = configuration[
            "max_depth"
        ]

        fold_frame["min_samples_leaf"] = configuration[
            "min_samples_leaf"
        ]

        fold_frame["class_weight"] = row[
            "class_weight"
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
            f"Depth={row['mean_tree_depth']:.2f} | "
            f"Fit={row['total_fit_seconds']:.2f}s",
            flush=True,
        )

    # --------------------------------------------------
    # Consolidate search results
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
        EXPECTED_CONFIGURATIONS
        * N_CV_SPLITS
    )

    expected_predictions = (
        EXPECTED_CONFIGURATIONS
        * len(X)
    )

    if len(ranked) != EXPECTED_CONFIGURATIONS:

        raise ValueError(
            "Incomplete hyperparameter search."
        )

    if len(combined_folds) != expected_fits:

        raise ValueError(
            "Incorrect model-fold count."
        )

    if len(combined_predictions) != expected_predictions:

        raise ValueError(
            "Incorrect search prediction count."
        )

    if combined_folds.duplicated(
        ["model", "fold"]
    ).any():

        raise ValueError(
            "Duplicate model-fold records."
        )

    if combined_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError(
            "Duplicate customer-model predictions."
        )

    if combined_predictions.isna().any().any():

        raise ValueError(
            "Missing search predictions."
        )

    if not combined_predictions.groupby(
        "model"
    ).size().eq(len(X)).all():

        raise ValueError(
            "Incomplete model prediction coverage."
        )

    selections = select_candidate_roles(
        ranked
    )

    complexity = create_complexity_summary(
        ranked
    )

    hyperparameters = create_hyperparameter_summary(
        ranked
    )

    paired = create_paired_tuning_comparison(
        ranked,
        combined_folds,
        baseline_folds,
    )

    if len(complexity) != 6:

        raise ValueError(
            "Incomplete complexity summary."
        )

    if len(hyperparameters) != 10:

        raise ValueError(
            "Incorrect hyperparameter summary size."
        )

    if len(paired) != 72:

        raise ValueError(
            "Incorrect paired comparison count."
        )

    # --------------------------------------------------
    # Export aggregate results
    # --------------------------------------------------

    output_frames = {
        TABLE_DIR / "random_forest_tuning_results.csv":
            ranked,

        TABLE_DIR / "random_forest_tuning_fold_metrics.csv":
            combined_folds,

        TABLE_DIR / "random_forest_tuning_selected_candidates.csv":
            selections,

        TABLE_DIR / "random_forest_complexity_summary.csv":
            complexity,

        TABLE_DIR / "random_forest_hyperparameter_summary.csv":
            hyperparameters,

        TABLE_DIR / "random_forest_tuning_paired_comparison.csv":
            paired,

        PREDICTION_DIR / "random_forest_tuning_predictions.csv":
            combined_predictions,
    }

    exported_files = []

    for path, frame in output_frames.items():

        frame.to_csv(
            path,
            index=False,
        )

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

    metadata["logistic_tuning_metadata_sha256"] = (
        calculate_sha256(
            TABLE_DIR / "logistic_tuning_metadata.json"
        )
    )

    metadata_path = (
        TABLE_DIR / "random_forest_tuning_metadata.json"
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
    # Performance reporting
    # --------------------------------------------------

    print("\n=== TOP 15 RANDOM FOREST CONFIGURATIONS ===")

    print(
        ranked[
            [
                "rank",
                "specification",
                "class_weight",
                "max_depth",
                "min_samples_leaf",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
                "mean_generalisation_gap",
            ]
        ].head(15).round(6).to_string(index=False)
    )

    print("\n=== TREE COMPLEXITY SENSITIVITY ===")

    print(
        complexity.round(6)
        .to_string(index=False)
    )

    print("\n=== HYPERPARAMETER PERFORMANCE SUMMARY ===")

    print(
        hyperparameters.round(6)
        .to_string(index=False)
    )

    print("\n=== SELECTED CANDIDATES ===")

    print(
        selections.round(6)
        .to_string(index=False)
    )

    print("\n=== PAIRED PERFORMANCE IMPROVEMENTS ===")

    print(
        paired.loc[
            paired["metric"].isin([
                "roc_auc",
                "average_precision",
                "brier_score",
                "log_loss",
            ]),
            [
                "specification",
                "class_weight",
                "max_depth",
                "min_samples_leaf",
                "metric",
                "mean_difference",
                "folds_improved",
                "folds_worsened",
                "folds_tied",
            ],
        ].round(6).to_string(index=False)
    )

    # --------------------------------------------------
    # Compare leading candidate with previous benchmarks
    # --------------------------------------------------

    leader = ranked.iloc[0]

    best_existing_forest = (
        baseline_leaderboard.loc[
            baseline_leaderboard["family"].eq(
                "random_forest"
            ),
            "mean_roc_auc",
        ].max()
    )

    best_existing_xgboost = (
        baseline_leaderboard.loc[
            baseline_leaderboard["family"].eq(
                "xgboost"
            ),
            "mean_roc_auc",
        ].max()
    )

    best_optimised_logistic = (
        logistic_results["mean_roc_auc"].max()
    )

    reference = baseline_leaderboard.loc[
        baseline_leaderboard["model"].eq(
            leader["reference_model"]
        )
    ].iloc[0]

    original_gap = float(
        reference["mean_generalisation_gap"]
    )

    optimised_gap = float(
        leader["mean_generalisation_gap"]
    )

    relative_gap_reduction = (
        100 * (original_gap - optimised_gap)
        / original_gap
    )

    print("\n=== OPTIMISED RANDOM FOREST LEADER ===")

    print(f"Model: {leader['model']}")

    print(
        f"Specification: "
        f"{leader['specification']}"
    )

    print(
        f"Class weighting: "
        f"{leader['class_weight']}"
    )

    print(
        f"Maximum depth: "
        f"{leader['max_depth']}"
    )

    print(
        f"Minimum samples per leaf: "
        f"{leader['min_samples_leaf']}"
    )

    print(
        f"Mean training ROC-AUC: "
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
        f"Mean tree depth: "
        f"{leader['mean_tree_depth']:.4f}"
    )

    print(
        f"Mean tree leaves: "
        f"{leader['mean_tree_leaves']:.4f}"
    )

    print("\n=== OVERFITTING REDUCTION ===")

    print(f"Reference model: {leader['reference_model']}")
    print(f"Original generalisation gap: {original_gap:.6f}")
    print(f"Optimised generalisation gap: {optimised_gap:.6f}")

    print(
        f"Relative generalisation gap reduction: "
        f"{relative_gap_reduction:.2f}%"
    )

    print(
        "ROC-AUC gain vs equivalent Random Forest baseline: "
        f"{leader['roc_auc_gain_vs_reference']:.6f}"
    )

    print(
        "ROC-AUC gain vs best Random Forest baseline: "
        f"{leader['mean_roc_auc'] - best_existing_forest:.6f}"
    )

    print(
        "ROC-AUC difference vs optimised logistic: "
        f"{leader['mean_roc_auc'] - best_optimised_logistic:.6f}"
    )

    print(
        "ROC-AUC difference vs best XGBoost baseline: "
        f"{leader['mean_roc_auc'] - best_existing_xgboost:.6f}"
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

    total_trees = int(
        combined_folds["fitted_trees"].sum()
    )

    print("\n=== RANDOM FOREST OPTIMISATION SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Baseline integrity: PASSED")

    print(
        f"Configurations evaluated: "
        f"{len(ranked)}"
    )

    print(
        f"Models fitted: "
        f"{len(combined_folds)}"
    )

    print(
        f"Total trees fitted: "
        f"{total_trees:,}"
    )

    print(
        f"Out-of-fold predictions: "
        f"{len(combined_predictions):,}"
    )

    print("Validation coverage per model: 100%")
    print("Missing predictions: 0")
    print("Duplicate customer-model pairs: 0")
    print("Metric reconciliation: PASSED")
    print("Tree complexity diagnostics: PASSED")

    print(
        f"Candidate selection roles: "
        f"{len(selections)}"
    )

    print(
        f"Unique retained candidates: "
        f"{len(selected_names)}"
    )

    print("Final fitted models saved: 0")
    print("Protected test records used for modelling: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Random Forest optimisation: PASSED")


if __name__ == "__main__":
    main()
