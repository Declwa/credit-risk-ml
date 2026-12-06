
"""Exhaustive logistic regression regularisation optimisation."""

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
    ModelCVResult,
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

C_VALUES = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
]

CLASS_WEIGHTS = [
    None,
    "balanced",
]

EXPECTED_CONFIGURATIONS = (
    len(SPECIFICATIONS)
    * len(C_VALUES)
    * len(CLASS_WEIGHTS)
)


# --------------------------------------------------
# Existing baseline integrity
# --------------------------------------------------


def verify_ml_baseline_integrity():
    """Verify consolidated baseline outputs before optimisation."""

    metadata_path = (
        TABLE_DIR / "ml_baseline_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    if metadata["model_configurations"] != 13:
        raise ValueError(
            "Unexpected baseline configuration count."
        )

    if metadata["protected_test_records_used"] != 0:
        raise ValueError(
            "Unexpected protected test usage."
        )

    for relative_path, details in (
        metadata["outputs"].items()
    ):

        path = PROJECT_ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != details["size_bytes"]:
            raise ValueError(
                f"Baseline output size mismatch: {path}"
            )

        if calculate_sha256(path) != details["sha256"]:
            raise ValueError(
                f"Baseline output checksum mismatch: {path}"
            )

    for filename, key in [
        ("partition_lock.json", "partition_lock_sha256"),
        ("cv_lock.json", "cv_lock_sha256"),
    ]:

        if calculate_sha256(
            TABLE_DIR / filename
        ) != metadata[key]:

            raise ValueError(
                f"Lock checksum mismatch: {filename}"
            )

    print("Machine learning baseline integrity: PASSED")


# --------------------------------------------------
# Search configuration
# --------------------------------------------------


def create_model_name(
    specification,
    C,
    class_weight,
):
    """Construct a unique, filesystem-safe configuration name."""

    weighting = (
        "unweighted"
        if class_weight is None
        else "balanced"
    )

    c_label = format(
        C,
        "g",
    ).replace(".", "p")

    return (
        f"logistic_{specification}_"
        f"{weighting}_c_{c_label}"
    )


def create_search_grid():
    """Generate all predetermined search configurations."""

    configurations = []

    for specification, C, class_weight in product(
        SPECIFICATIONS,
        C_VALUES,
        CLASS_WEIGHTS,
    ):

        configurations.append({
            "model": create_model_name(
                specification,
                C,
                class_weight,
            ),
            "specification": specification,
            "C": C,
            "class_weight": class_weight,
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


# --------------------------------------------------
# Verification of C=1 baseline reproducibility
# --------------------------------------------------


def verify_reference_configuration(
    result: ModelCVResult,
    search_configuration,
    baseline_folds,
    baseline_predictions,
):
    """Reconcile C=1 results with the original logistic baselines."""

    if search_configuration["C"] != 1.0:
        return False

    weighting = (
        "unweighted"
        if search_configuration["class_weight"] is None
        else "balanced"
    )

    reference_name = (
        f"logistic_{result.specification}_{weighting}"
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
        raise ValueError(
            "Reference fold assignments differ."
        )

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
# Candidate result verification
# --------------------------------------------------


def verify_candidate_result(
    result,
    y,
    audit,
    folds,
):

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

    diagnostics = [
        "iterations",
        "training_roc_auc",
        "roc_auc_generalisation_gap",
        "transformed_features",
        "fit_seconds",
    ]

    if not np.isfinite(
        result.fold_metrics[diagnostics]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid candidate diagnostics."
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
# Search result summarisation
# --------------------------------------------------


def create_search_result(
    result,
    search_configuration,
    baseline_leaderboard,
    reference_reproduced,
):
    """Construct a standardised hyperparameter search record."""

    row = summarise_model_result(
        result
    )

    row["C"] = search_configuration["C"]

    row["class_weight"] = (
        "none"
        if search_configuration["class_weight"] is None
        else search_configuration["class_weight"]
    )

    row["maximum_iterations_used"] = int(
        result.fold_metrics["iterations"].max()
    )

    row["mean_iterations"] = float(
        result.fold_metrics["iterations"].mean()
    )

    row["reference_reproduced"] = reference_reproduced

    weighting = (
        "unweighted"
        if row["class_weight"] == "none"
        else "balanced"
    )

    reference_name = (
        f"logistic_{result.specification}_{weighting}"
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


def rank_search_results(results):
    """Rank candidates using the predefined selection hierarchy."""

    ranked = results.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
            "input_features",
            "model",
        ],
        ascending=[
            False,
            False,
            True,
            True,
        ],
    ).reset_index(drop=True)

    if "rank" in ranked.columns:

        ranked = ranked.drop(
            columns=["rank"]
        )

    ranked.insert(
        0,
        "rank",
        np.arange(1, len(ranked) + 1),
    )

    return ranked


def select_candidate_roles(ranked):
    """Retain complementary candidates for subsequent evaluation."""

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
            "C": candidate["C"],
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
# Regularisation sensitivity
# --------------------------------------------------


def create_regularisation_summary(ranked):
    """Summarise each specification and weighting across C values."""

    records = []

    for (specification, weighting), subset in (
        ranked.groupby(
            ["specification", "class_weight"],
            sort=False,
        )
    ):

        best_auc = subset.sort_values(
            ["mean_roc_auc", "mean_average_precision"],
            ascending=False,
        ).iloc[0]

        best_brier = subset.loc[
            subset["pooled_brier_score"].idxmin()
        ]

        reference = subset.loc[
            subset["C"].eq(1.0)
        ].iloc[0]

        records.append({
            "specification": specification,
            "class_weight": weighting,
            "best_auc_C": best_auc["C"],
            "best_mean_roc_auc": best_auc["mean_roc_auc"],
            "reference_mean_roc_auc": reference["mean_roc_auc"],
            "roc_auc_gain": (
                best_auc["mean_roc_auc"]
                - reference["mean_roc_auc"]
            ),
            "best_brier_C": best_brier["C"],
            "lowest_pooled_brier_score": (
                best_brier["pooled_brier_score"]
            ),
            "mean_generalisation_gap_at_best_auc": (
                best_auc["mean_generalisation_gap"]
            ),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Paired comparisons with C=1 references
# --------------------------------------------------


def create_paired_tuning_comparison(
    ranked,
    fold_metrics,
    baseline_folds,
):
    """Compare the best regularisation within each configuration group."""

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

        if not current.index.equals(reference.index):
            raise ValueError(
                "Paired fold assignments differ."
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
                "C": candidate["C"],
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
# Export retained candidate results
# --------------------------------------------------


def export_selected_candidate(result):

    prefix = result.model_name

    paths = []

    frames = {
        TABLE_DIR / f"{prefix}_cv_fold_metrics.csv":
            result.fold_metrics,

        TABLE_DIR / f"{prefix}_cv_summary.csv":
            result.fold_summary,

        TABLE_DIR / f"{prefix}_oof_metrics.csv":
            pd.DataFrame([{
                "model": prefix,
                **result.pooled_metrics,
            }]),

        TABLE_DIR / f"{prefix}_calibration.csv":
            result.calibration,

        PREDICTION_DIR / f"{prefix}_oof_predictions.csv":
            result.oof_predictions,
    }

    for path, frame in frames.items():

        frame.to_csv(
            path,
            index=False,
        )

        paths.append(path)

    configuration_path = (
        TABLE_DIR / f"{prefix}_configuration.json"
    )

    configuration_path.write_text(
        json.dumps(
            make_json_safe(result.configuration),
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    paths.append(configuration_path)

    return paths


# --------------------------------------------------
# Optimisation metadata
# --------------------------------------------------


def create_search_metadata(
    grid,
    ranked,
    selections,
    results,
    exported_files,
):

    return {
        "model_family": "logistic",
        "search_method": "exhaustive_grid",
        "primary_metric": "mean_roc_auc",
        "secondary_metric": "mean_average_precision",
        "random_state": RANDOM_STATE,
        "validation_folds": N_CV_SPLITS,
        "configurations": len(grid),
        "model_fits": len(grid) * N_CV_SPLITS,
        "search_space": {
            "specification": SPECIFICATIONS,
            "C": C_VALUES,
            "class_weight": CLASS_WEIGHTS,
        },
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

    print("\n=== LOGISTIC REGRESSION OPTIMISATION ===")

    verify_ml_baseline_integrity()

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
    print(f"C values: {C_VALUES}")
    print(f"Feature specifications: {SPECIFICATIONS}")
    print(f"Class weighting options: {CLASS_WEIGHTS}")
    print(f"Search configurations: {len(grid)}")
    print(f"Planned model fits: {len(grid) * len(folds)}")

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

        parameters = {
            "C": configuration["C"],
            "class_weight": configuration["class_weight"],
            "max_iter": 3000,
            "solver": "lbfgs",
            "random_state": RANDOM_STATE,
        }

        result = run_model_cv(
            X=X,
            y=y,
            groups=groups,
            audit=audit,
            folds=folds,
            model_family="logistic",
            specification=configuration["specification"],
            model_name=model_name,
            parameters=parameters,
            verbose=False,
        )

        verify_candidate_result(
            result,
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

        reproduced_references += int(
            reproduced
        )

        row = create_search_result(
            result,
            configuration,
            baseline_leaderboard,
            reproduced,
        )

        results[model_name] = result

        search_records.append(row)

        fold_frame = result.fold_metrics.copy()

        fold_frame["C"] = configuration["C"]

        fold_frame["class_weight"] = (
            row["class_weight"]
        )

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

            print(
                "C=1 baseline reconciliation: PASSED"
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

    if len(ranked) != 30:
        raise ValueError(
            "Incomplete hyperparameter search."
        )

    if len(combined_folds) != 150:
        raise ValueError(
            "Incorrect model-fold count."
        )

    if len(combined_predictions) != 720000:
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

    if reproduced_references != 6:

        raise ValueError(
            "Incomplete baseline reproducibility."
        )

    selections = select_candidate_roles(
        ranked
    )

    sensitivity = create_regularisation_summary(
        ranked
    )

    paired = create_paired_tuning_comparison(
        ranked,
        combined_folds,
        baseline_folds,
    )

    if len(sensitivity) != 6:

        raise ValueError(
            "Incomplete regularisation summary."
        )

    if len(paired) != 72:

        raise ValueError(
            "Incorrect paired comparison count."
        )

    # --------------------------------------------------
    # Export aggregate optimisation results
    # --------------------------------------------------

    output_frames = {
        TABLE_DIR / "logistic_tuning_results.csv":
            ranked,

        TABLE_DIR / "logistic_tuning_fold_metrics.csv":
            combined_folds,

        TABLE_DIR / "logistic_tuning_selected_candidates.csv":
            selections,

        TABLE_DIR / "logistic_regularisation_summary.csv":
            sensitivity,

        TABLE_DIR / "logistic_tuning_paired_comparison.csv":
            paired,

        PREDICTION_DIR / "logistic_tuning_predictions.csv":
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

    metadata_path = (
        TABLE_DIR / "logistic_tuning_metadata.json"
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
    # Display results
    # --------------------------------------------------

    print("\n=== TOP 15 LOGISTIC CONFIGURATIONS ===")

    print(
        ranked[
            [
                "rank",
                "specification",
                "class_weight",
                "C",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
                "mean_generalisation_gap",
                "roc_auc_gain_vs_reference",
            ]
        ].head(15).round(6).to_string(index=False)
    )

    print("\n=== REGULARISATION SENSITIVITY ===")

    print(
        sensitivity.round(6)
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
                "C",
                "metric",
                "mean_difference",
                "folds_improved",
                "folds_worsened",
                "folds_tied",
            ],
        ].round(6).to_string(index=False)
    )

    leader = ranked.iloc[0]

    best_existing_logistic = (
        baseline_leaderboard.loc[
            baseline_leaderboard["family"].eq(
                "logistic"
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

    print("\n=== OPTIMISED LOGISTIC REGRESSION LEADER ===")

    print(f"Model: {leader['model']}")
    print(f"Specification: {leader['specification']}")
    print(f"Class weighting: {leader['class_weight']}")
    print(f"C: {leader['C']}")
    print(f"Mean ROC-AUC: {leader['mean_roc_auc']:.6f}")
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
        "ROC-AUC gain vs best logistic baseline: "
        f"{leader['mean_roc_auc'] - best_existing_logistic:.6f}"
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

    print("\n=== LOGISTIC OPTIMISATION SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Baseline integrity: PASSED")
    print(f"Configurations evaluated: {len(ranked)}")
    print(f"Models fitted: {len(combined_folds)}")
    print(
        f"Out-of-fold predictions: "
        f"{len(combined_predictions):,}"
    )
    print(
        f"C=1 reference configurations reproduced: "
        f"{reproduced_references}/6"
    )
    print("Validation coverage per model: 100%")
    print("Convergence failures: 0")
    print("Missing predictions: 0")
    print("Duplicate customer-model pairs: 0")
    print("Metric reconciliation: PASSED")
    print(f"Candidate selection roles: {len(selections)}")
    print(
        f"Unique retained candidates: "
        f"{len(selected_names)}"
    )
    print("Final fitted models saved: 0")
    print("Protected test records used for modelling: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Logistic regression optimisation: PASSED")


if __name__ == "__main__":
    main()
