
"""Audit and compare all credit risk modelling experiments."""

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

from src.compare_features import (
    COMPARISON_METRICS,
    verify_prediction_alignment,
)

from src.consolidate_predictions import (
    calculate_sha256,
)

from src.compare_ml_baselines import (
    evaluate_at_target_recall,
)

from src.evaluation import (
    evaluate_probabilities,
    create_calibration_table,
)

from src.tune_logistic import (
    verify_ml_baseline_integrity,
    rank_search_results,
)

from src.tune_xgboost import (
    verify_previous_tuning,
)

from src.baseline_xgboost import (
    make_json_safe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)

FAMILIES = [
    "logistic",
    "random_forest",
    "xgboost",
]

EXPECTED_COUNTS = {
    "baseline": 13,
    "logistic": 30,
    "random_forest": 36,
    "xgboost": 48,
}

RECALL_TARGETS = [
    0.40,
    0.60,
    0.80,
]

PREDICTION_COLUMNS = [
    ID_COLUMN,
    "profile_group",
    "validation_fold",
    TARGET,
    "predicted_probability",
    "predicted_class",
    "model",
]


# --------------------------------------------------
# Experiment loading
# --------------------------------------------------


def load_experiment(experiment):
    """Load an integrity-verified modelling experiment."""

    if experiment not in EXPECTED_COUNTS:

        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    if experiment == "baseline":

        verify_ml_baseline_integrity()

        results = pd.read_csv(
            TABLE_DIR / "ml_baseline_leaderboard.csv"
        )

        folds = pd.read_csv(
            TABLE_DIR / "ml_baseline_all_fold_metrics.csv"
        )

        predictions = pd.read_csv(
            PREDICTION_DIR
            / "ml_baseline_predictions_long.csv",
            dtype={"profile_group": "uint64"},
        )

    else:

        results = verify_previous_tuning(
            experiment
        )

        folds = pd.read_csv(
            TABLE_DIR
            / f"{experiment}_tuning_fold_metrics.csv"
        )

        predictions = pd.read_csv(
            PREDICTION_DIR
            / f"{experiment}_tuning_predictions.csv",
            dtype={"profile_group": "uint64"},
        )

        results = results.rename(
            columns={"model_family": "family"}
        )

    expected = EXPECTED_COUNTS[experiment]

    if len(results) != expected:

        raise ValueError(
            f"Incorrect configuration count: {experiment}"
        )

    if not results["model"].is_unique:

        raise ValueError(
            "Duplicate configuration identifiers."
        )

    if len(folds) != expected * N_CV_SPLITS:

        raise ValueError(
            "Incorrect model-fold count."
        )

    if len(predictions) != expected * 24000:

        raise ValueError(
            "Incorrect prediction count."
        )

    expected_models = set(results["model"])

    if set(folds["model"]) != expected_models:

        raise ValueError(
            "Fold metric model coverage differs."
        )

    if set(predictions["model"]) != expected_models:

        raise ValueError(
            "Prediction model coverage differs."
        )

    if folds.duplicated(
        ["model", "fold"]
    ).any():

        raise ValueError(
            "Duplicate model-fold results."
        )

    if predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError(
            "Duplicate customer-model predictions."
        )

    if predictions[PREDICTION_COLUMNS].isna().any().any():

        raise ValueError(
            "Missing customer-level predictions."
        )

    results["experiment"] = experiment

    results["evaluation_stage"] = (
        "baseline"
        if experiment == "baseline"
        else "optimised"
    )

    return results, folds, predictions


# --------------------------------------------------
# Independent model audit
# --------------------------------------------------


def audit_model(
    model_name,
    predictions,
    stored_folds,
    stored_summary,
    y,
    audit,
    frozen_folds,
):
    """Recalculate fold and pooled metrics from saved probabilities."""

    if len(predictions) != len(y):

        raise ValueError(
            f"Incomplete predictions: {model_name}"
        )

    if not predictions[ID_COLUMN].is_unique:

        raise ValueError(
            f"Duplicate customers: {model_name}"
        )

    verify_prediction_alignment(
        predictions,
        y,
        audit,
        frozen_folds,
    )

    stored_folds = (
        stored_folds
        .sort_values("fold")
        .reset_index(drop=True)
    )

    np.testing.assert_array_equal(
        stored_folds["fold"],
        np.arange(1, N_CV_SPLITS + 1),
    )

    fold_records = []

    for fold_number, (_, val_idx) in enumerate(
        frozen_folds,
        start=1,
    ):

        fold_predictions = predictions.iloc[val_idx]

        metrics = evaluate_probabilities(
            y.iloc[val_idx],
            fold_predictions["predicted_probability"],
        )

        reference = stored_folds.iloc[
            fold_number - 1
        ]

        for metric, value in metrics.items():

            np.testing.assert_allclose(
                value,
                reference[metric],
                rtol=1e-6,
                atol=1e-8,
                err_msg=(
                    f"{model_name}, fold "
                    f"{fold_number}, {metric}"
                ),
            )

        fold_records.append({
            "model": model_name,
            "fold": fold_number,
            **metrics,
        })

    recalculated_folds = pd.DataFrame(
        fold_records
    )

    pooled = evaluate_probabilities(
        predictions[TARGET],
        predictions["predicted_probability"],
    )

    for metric in COMPARISON_METRICS:

        np.testing.assert_allclose(
            recalculated_folds[metric].mean(),
            stored_summary[f"mean_{metric}"],
            rtol=1e-6,
            atol=1e-8,
            err_msg=f"{model_name}: mean {metric}",
        )

        np.testing.assert_allclose(
            recalculated_folds[metric].std(ddof=1),
            stored_summary[f"std_{metric}"],
            rtol=1e-6,
            atol=1e-8,
            err_msg=f"{model_name}: SD {metric}",
        )

        np.testing.assert_allclose(
            pooled[metric],
            stored_summary[f"pooled_{metric}"],
            rtol=1e-6,
            atol=1e-8,
            err_msg=f"{model_name}: pooled {metric}",
        )

    for metric in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]:

        if pooled[metric] != stored_summary[metric]:

            raise ValueError(
                f"Confusion count mismatch: "
                f"{model_name}, {metric}"
            )

    return {
        "model": model_name,
        "customers": len(predictions),
        "folds": len(recalculated_folds),
        "defaults": pooled["defaults"],
        "metric_reconciliation": "passed",
        "prediction_alignment": "passed",
        "validation_coverage": 1.0,
    }


def audit_experiment(
    results,
    fold_metrics,
    predictions,
    y,
    audit,
    frozen_folds,
):
    """Audit every candidate in an experiment."""

    records = []

    prediction_groups = predictions.groupby(
        "model",
        sort=False,
    )

    metric_groups = fold_metrics.groupby(
        "model",
        sort=False,
    )

    total = len(results)

    for index, summary in enumerate(
        results.to_dict("records"),
        start=1,
    ):

        model_name = summary["model"]

        model_predictions = (
            prediction_groups
            .get_group(model_name)
            .reset_index(drop=True)
        )

        model_folds = metric_groups.get_group(
            model_name
        )

        record = audit_model(
            model_name,
            model_predictions,
            model_folds,
            summary,
            y,
            audit,
            frozen_folds,
        )

        record["experiment"] = summary[
            "experiment"
        ]

        records.append(record)

        print(
            f"[{index:02d}/{total}] "
            f"{model_name}: VERIFIED",
            flush=True,
        )

    return pd.DataFrame(records)


# --------------------------------------------------
# Complete experiment leaderboard
# --------------------------------------------------


def create_unified_leaderboard(result_frames):
    """Combine original and optimised experiments."""

    leaderboard = pd.concat(
        result_frames,
        ignore_index=True,
        sort=False,
    )

    if len(leaderboard) != 127:

        raise ValueError(
            "Expected 127 evaluated experiment entries."
        )

    if not leaderboard["model"].is_unique:

        raise ValueError(
            "Duplicate experiment model identifiers."
        )

    dummy_brier = leaderboard.loc[
        leaderboard["model"].eq("dummy_prior"),
        "pooled_brier_score",
    ].iloc[0]

    leaderboard["pooled_brier_skill_score"] = (
        1
        - leaderboard["pooled_brier_score"]
        / dummy_brier
    )

    baseline_auc = (
        leaderboard.loc[
            leaderboard["evaluation_stage"].eq(
                "baseline"
            )
        ]
        .groupby("family")["mean_roc_auc"]
        .max()
    )

    leaderboard["best_family_baseline_auc"] = (
        leaderboard["family"].map(baseline_auc)
    )

    leaderboard["auc_gain_vs_family_baseline"] = (
        leaderboard["mean_roc_auc"]
        - leaderboard["best_family_baseline_auc"]
    )

    leaderboard["is_reproduced_reference"] = False

    logistic_reference = (
        leaderboard["experiment"].eq("logistic")
        & leaderboard["C"].eq(1.0)
    )

    xgboost_reference = (
        leaderboard["experiment"].eq("xgboost")
        & leaderboard["profile"].eq("reference")
        & leaderboard["class_weight"].eq("none")
    )

    leaderboard.loc[
        logistic_reference | xgboost_reference,
        "is_reproduced_reference",
    ] = True

    if leaderboard[
        "is_reproduced_reference"
    ].sum() != 9:

        raise ValueError(
            "Incorrect reproduced reference count."
        )

    leaderboard = rank_search_results(
        leaderboard
    )

    leaderboard = leaderboard.rename(
        columns={"rank": "overall_rank"}
    )

    return leaderboard


def create_unique_configuration_leaderboard(
    leaderboard,
):
    """Remove duplicate baseline entries reproduced during tuning."""

    reproduced = leaderboard.loc[
        leaderboard["is_reproduced_reference"]
    ]

    reference_names = set(
        reproduced["reference_model"]
    )

    if len(reference_names) != 9:

        raise ValueError(
            "Incorrect unique reference mapping."
        )

    unique = leaderboard.loc[
        ~leaderboard["model"].isin(
            reference_names
        )
    ].copy()

    if len(unique) != 118:

        raise ValueError(
            "Expected 118 distinct configurations."
        )

    unique = unique.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
            "input_features",
            "model",
        ],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    unique.insert(
        0,
        "unique_rank",
        np.arange(1, len(unique) + 1),
    )

    return unique


# --------------------------------------------------
# Family-level performance improvement
# --------------------------------------------------


def create_family_improvement_summary(
    leaderboard,
):

    records = []

    for family in FAMILIES:

        subset = leaderboard.loc[
            leaderboard["family"].eq(family)
        ]

        baseline = subset.loc[
            subset["evaluation_stage"].eq(
                "baseline"
            )
        ]

        optimised = subset.loc[
            subset["evaluation_stage"].eq(
                "optimised"
            )
        ]

        baseline_leader = baseline.loc[
            baseline["mean_roc_auc"].idxmax()
        ]

        optimised_leader = optimised.loc[
            optimised["mean_roc_auc"].idxmax()
        ]

        brier_leader = optimised.loc[
            optimised["pooled_brier_score"].idxmin()
        ]

        records.append({
            "family": family,
            "baseline_auc_model": (
                baseline_leader["model"]
            ),
            "baseline_auc": (
                baseline_leader["mean_roc_auc"]
            ),
            "optimised_auc_model": (
                optimised_leader["model"]
            ),
            "optimised_auc": (
                optimised_leader["mean_roc_auc"]
            ),
            "roc_auc_gain": (
                optimised_leader["mean_roc_auc"]
                - baseline_leader["mean_roc_auc"]
            ),
            "baseline_best_average_precision": (
                baseline["mean_average_precision"].max()
            ),
            "optimised_best_average_precision": (
                optimised["mean_average_precision"].max()
            ),
            "baseline_lowest_brier": (
                baseline["pooled_brier_score"].min()
            ),
            "optimised_lowest_brier": (
                optimised["pooled_brier_score"].min()
            ),
            "best_probability_model": (
                brier_leader["model"]
            ),
            "optimised_auc_leader_gap": (
                optimised_leader[
                    "mean_generalisation_gap"
                ]
            ),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Pareto efficiency
# --------------------------------------------------


def create_pareto_frontier(leaderboard):
    """Identify non-dominated unweighted configurations.

    Objectives:
        Maximise ROC-AUC and average precision.
        Minimise pooled Brier score and input feature count.
    """

    candidates = leaderboard.loc[
        leaderboard["class_weight"].eq("none")
        & leaderboard["family"].isin(FAMILIES)
    ].copy()

    objectives = np.column_stack([
        candidates["mean_roc_auc"],
        candidates["mean_average_precision"],
        -candidates["pooled_brier_score"],
        -candidates["input_features"],
    ]).astype(float)

    if not np.isfinite(objectives).all():

        raise ValueError(
            "Non-finite Pareto objectives."
        )

    efficient = np.ones(
        len(candidates),
        dtype=bool,
    )

    for index, current in enumerate(
        objectives
    ):

        dominates = (
            np.all(
                objectives >= current,
                axis=1,
            )
            & np.any(
                objectives > current,
                axis=1,
            )
        )

        efficient[index] = not dominates.any()

    candidates["pareto_efficient"] = efficient

    return candidates.loc[
        candidates["pareto_efficient"]
    ].sort_values(
        "mean_roc_auc",
        ascending=False,
    ).reset_index(drop=True)


# --------------------------------------------------
# Candidate shortlist
# --------------------------------------------------


def create_candidate_roles(leaderboard):
    """Select complementary candidates from each model family."""

    records = []

    for family in FAMILIES:

        subset = leaderboard.loc[
            leaderboard["family"].eq(family)
        ].sort_values(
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
        )

        unweighted = subset.loc[
            subset["class_weight"].eq("none")
        ]

        reduced = subset.loc[
            subset["specification"].eq("reduced")
        ]

        roles = [
            (
                "best_discrimination",
                subset.iloc[0],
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
                subset.loc[
                    subset["pooled_brier_score"].idxmin()
                ],
            ),
        ]

        for role, candidate in roles:

            records.append({
                "family": family,
                "selection_role": role,
                "model": candidate["model"],
                "specification": candidate[
                    "specification"
                ],
                "class_weight": candidate[
                    "class_weight"
                ],
                "mean_roc_auc": candidate[
                    "mean_roc_auc"
                ],
                "mean_average_precision": candidate[
                    "mean_average_precision"
                ],
                "pooled_brier_score": candidate[
                    "pooled_brier_score"
                ],
                "input_features": candidate[
                    "input_features"
                ],
            })

    return pd.DataFrame(records)


def create_shortlist(leaderboard, roles):
    """Deduplicate candidate roles into a model shortlist."""

    names = roles["model"].unique()

    shortlist = leaderboard.loc[
        leaderboard["model"].isin(names)
    ].copy()

    role_labels = (
        roles.groupby("model")["selection_role"]
        .agg("; ".join)
    )

    shortlist["selection_roles"] = (
        shortlist["model"].map(role_labels)
    )

    shortlist = shortlist.sort_values(
        "mean_roc_auc",
        ascending=False,
    ).reset_index(drop=True)

    shortlist.insert(
        0,
        "shortlist_rank",
        np.arange(1, len(shortlist) + 1),
    )

    if len(shortlist) != len(names):

        raise ValueError(
            "Incomplete candidate shortlist."
        )

    return shortlist


# --------------------------------------------------
# Shortlisted prediction consolidation
# --------------------------------------------------


def collect_shortlisted_predictions(
    shortlist,
    prediction_frames,
):

    names = set(shortlist["model"])

    frames = []

    for predictions in prediction_frames:

        subset = predictions.loc[
            predictions["model"].isin(names),
            PREDICTION_COLUMNS,
        ]

        if not subset.empty:

            frames.append(
                subset.copy()
            )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    expected_rows = (
        len(shortlist) * 24000
    )

    if len(combined) != expected_rows:

        raise ValueError(
            "Incomplete shortlisted predictions."
        )

    if combined.duplicated(
        [ID_COLUMN, "model"]
    ).any():

        raise ValueError(
            "Duplicate shortlisted predictions."
        )

    if combined.isna().any().any():

        raise ValueError(
            "Missing shortlisted predictions."
        )

    if set(combined["model"]) != names:

        raise ValueError(
            "Incorrect shortlist model coverage."
        )

    if not combined.groupby(
        "model"
    ).size().eq(24000).all():

        raise ValueError(
            "Incomplete model prediction coverage."
        )

    for column in [
        TARGET,
        "profile_group",
        "validation_fold",
    ]:

        consistent = (
            combined.groupby(ID_COLUMN)[column]
            .nunique()
            .eq(1)
            .all()
        )

        if not consistent:

            raise ValueError(
                f"Inconsistent customer attribute: {column}"
            )

    wide = (
        combined.pivot(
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

    if len(wide) != 24000:

        raise ValueError(
            "Incorrect wide prediction count."
        )

    if wide.isna().any().any():

        raise ValueError(
            "Missing wide predictions."
        )

    return combined, wide


# --------------------------------------------------
# Matched operating points
# --------------------------------------------------


def create_shortlist_operating_points(
    shortlist,
    predictions,
):

    records = []

    groups = predictions.groupby(
        "model",
        sort=False,
    )

    for row in shortlist.to_dict("records"):

        subset = groups.get_group(
            row["model"]
        )

        for target in RECALL_TARGETS:

            metrics = evaluate_at_target_recall(
                subset[TARGET],
                subset["predicted_probability"],
                target_recall=target,
            )

            records.append({
                "model": row["model"],
                "family": row["family"],
                "specification": row["specification"],
                "class_weight": row["class_weight"],
                **metrics,
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# Calibration and correlations
# --------------------------------------------------


def create_shortlist_calibration(
    predictions,
):

    frames = []

    for name, subset in predictions.groupby(
        "model",
        sort=False,
    ):

        table = create_calibration_table(
            subset[TARGET],
            subset["predicted_probability"],
        )

        table.insert(
            0,
            "model",
            name,
        )

        frames.append(table)

    return pd.concat(
        frames,
        ignore_index=True,
    )


# --------------------------------------------------
# Reproducible candidate configurations
# --------------------------------------------------


def create_candidate_manifest(shortlist):
    """Retain exact candidate settings without fitting final models."""

    metadata = {}

    for family in FAMILIES:

        path = (
            TABLE_DIR
            / f"{family}_tuning_metadata.json"
        )

        metadata[family] = json.loads(
            path.read_text(encoding="utf-8")
        )

    candidates = []

    for row in shortlist.to_dict("records"):

        family = row["family"]

        name = row["model"]

        if row["evaluation_stage"] == "optimised":

            configuration = metadata[family][
                "candidate_configurations"
            ][name]

        else:

            configuration = {
                "model": name,
                "model_family": family,
                "specification": row["specification"],
                "baseline_reference": True,
            }

            if family == "logistic":

                configuration[
                    "requested_parameters"
                ] = {
                    "C": 1.0,
                    "class_weight": (
                        None
                        if row["class_weight"] == "none"
                        else row["class_weight"]
                    ),
                    "solver": "lbfgs",
                    "max_iter": 3000,
                }

            else:

                path = (
                    TABLE_DIR
                    / f"{name}_configuration.json"
                )

                configuration = json.loads(
                    path.read_text(encoding="utf-8")
                )

        candidates.append({
            "model": name,
            "family": family,
            "specification": row["specification"],
            "class_weight": row["class_weight"],
            "selection_roles": (
                row["selection_roles"].split("; ")
            ),
            "configuration": configuration,
            "development_metrics": {
                "mean_roc_auc": row["mean_roc_auc"],
                "mean_average_precision": (
                    row["mean_average_precision"]
                ),
                "pooled_brier_score": (
                    row["pooled_brier_score"]
                ),
            },
        })

    return {
        "status": "provisional_development_shortlist",
        "primary_ranking_metric": "mean_roc_auc",
        "final_model_selected": False,
        "final_threshold_selected": False,
        "calibration_completed": False,
        "protected_test_records_used": 0,
        "provisional_auc_leader": (
            shortlist.iloc[0]["model"]
        ),
        "unique_candidates": len(candidates),
        "candidates": candidates,
    }


# --------------------------------------------------
# Main comparison
# --------------------------------------------------


def main():

    start = time.perf_counter()

    print("\n=== OPTIMISED MODEL COMPARISON ===")

    X, y, groups, audit = load_modelling_data()

    frozen_folds = load_frozen_cv_folds(
        X,
        y,
        groups,
        audit,
    )

    result_frames = []
    prediction_frames = []
    audit_frames = []

    audited_folds = 0

    for experiment in EXPECTED_COUNTS:

        print(
            f"\n=== AUDITING {experiment.upper()} ==="
        )

        results, fold_metrics, predictions = (
            load_experiment(experiment)
        )

        model_audit = audit_experiment(
            results,
            fold_metrics,
            predictions,
            y,
            audit,
            frozen_folds,
        )

        result_frames.append(results)

        prediction_frames.append(predictions)

        audit_frames.append(model_audit)

        audited_folds += len(fold_metrics)

    # --------------------------------------------------
    # Complete leaderboard
    # --------------------------------------------------

    leaderboard = create_unified_leaderboard(
        result_frames
    )

    unique_leaderboard = (
        create_unique_configuration_leaderboard(
            leaderboard
        )
    )

    audit_summary = pd.concat(
        audit_frames,
        ignore_index=True,
    )

    total_predictions = sum(
        len(frame)
        for frame in prediction_frames
    )

    assert len(audit_summary) == 127

    assert audited_folds == 635

    assert total_predictions == 3048000

    assert audit_summary[
        "validation_coverage"
    ].eq(1.0).all()

    family_summary = (
        create_family_improvement_summary(
            leaderboard
        )
    )

    pareto = create_pareto_frontier(
        unique_leaderboard
    )

    roles = create_candidate_roles(
        unique_leaderboard
    )

    shortlist = create_shortlist(
        unique_leaderboard,
        roles,
    )

    assert len(roles) == 12

    # --------------------------------------------------
    # Candidate-level analysis
    # --------------------------------------------------

    long_predictions, wide_predictions = (
        collect_shortlisted_predictions(
            shortlist,
            prediction_frames,
        )
    )

    del prediction_frames

    operating_points = (
        create_shortlist_operating_points(
            shortlist,
            long_predictions,
        )
    )

    calibration = create_shortlist_calibration(
        long_predictions
    )

    correlations = wide_predictions[
        shortlist["model"].tolist()
    ].corr(method="spearman")

    candidate_manifest = (
        create_candidate_manifest(
            shortlist
        )
    )

    assert len(operating_points) == (
        len(shortlist) * 3
    )

    assert correlations.shape == (
        len(shortlist),
        len(shortlist),
    )

    # --------------------------------------------------
    # Export consolidated results
    # --------------------------------------------------

    outputs = {
        TABLE_DIR / "optimised_model_leaderboard.csv":
            leaderboard,

        TABLE_DIR / "unique_model_leaderboard.csv":
            unique_leaderboard,

        TABLE_DIR / "optimisation_audit.csv":
            audit_summary,

        TABLE_DIR / "model_family_improvements.csv":
            family_summary,

        TABLE_DIR / "model_pareto_frontier.csv":
            pareto,

        TABLE_DIR / "model_candidate_roles.csv":
            roles,

        TABLE_DIR / "model_shortlist.csv":
            shortlist,

        TABLE_DIR / "shortlist_matched_recall.csv":
            operating_points,

        TABLE_DIR / "shortlist_calibration.csv":
            calibration,

        PREDICTION_DIR / "shortlist_predictions_long.csv":
            long_predictions,

        PREDICTION_DIR / "shortlist_predictions_wide.csv":
            wide_predictions,
    }

    exported_files = []

    for path, frame in outputs.items():

        frame.to_csv(
            path,
            index=False,
        )

        exported_files.append(path)

    correlation_path = (
        TABLE_DIR
        / "shortlist_prediction_correlations.csv"
    )

    correlations.to_csv(
        correlation_path,
        index_label="model",
    )

    exported_files.append(
        correlation_path
    )

    manifest_path = (
        TABLE_DIR
        / "provisional_candidate_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            make_json_safe(candidate_manifest),
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    exported_files.append(manifest_path)

    # --------------------------------------------------
    # Reproducibility metadata
    # --------------------------------------------------

    dependency_files = [
        "partition_lock.json",
        "cv_lock.json",
        "ml_baseline_metadata.json",
        "logistic_tuning_metadata.json",
        "random_forest_tuning_metadata.json",
        "xgboost_tuning_metadata.json",
    ]

    metadata = {
        "dataset": "development",
        "customers": len(X),
        "evaluated_experiment_entries": len(leaderboard),
        "distinct_configurations": len(
            unique_leaderboard
        ),
        "reproduced_reference_configurations": 9,
        "model_fold_results_audited": audited_folds,
        "prediction_records_audited": total_predictions,
        "selection_roles": len(roles),
        "unique_shortlisted_candidates": len(shortlist),
        "pareto_efficient_candidates": len(pareto),
        "matched_recall_targets": RECALL_TARGETS,
        "primary_metric": "mean_roc_auc",
        "final_model_selected": False,
        "protected_test_records_used": 0,
        "dependencies": {
            filename: calculate_sha256(
                TABLE_DIR / filename
            )
            for filename in dependency_files
        },
        "outputs": {
            path.relative_to(
                PROJECT_ROOT
            ).as_posix(): {
                "sha256": calculate_sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in exported_files
        },
    }

    metadata_path = (
        TABLE_DIR
        / "optimised_model_comparison_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------
    # Performance reporting
    # --------------------------------------------------

    print("\n=== TOP 15 DISTINCT CONFIGURATIONS ===")

    print(
        unique_leaderboard[
            [
                "unique_rank",
                "model",
                "mean_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
                "mean_generalisation_gap",
            ]
        ].head(15).round(6).to_string(index=False)
    )

    print("\n=== MODEL FAMILY IMPROVEMENTS ===")

    print(
        family_summary[
            [
                "family",
                "baseline_auc",
                "optimised_auc",
                "roc_auc_gain",
                "baseline_lowest_brier",
                "optimised_lowest_brier",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== UNWEIGHTED PARETO FRONTIER ===")

    print(
        pareto[
            [
                "model",
                "input_features",
                "mean_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PROVISIONAL MODEL SHORTLIST ===")

    print(
        shortlist[
            [
                "shortlist_rank",
                "model",
                "mean_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
                "mean_generalisation_gap",
                "input_features",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== CANDIDATE SELECTION ROLES ===")

    print(
        roles[
            [
                "family",
                "selection_role",
                "model",
            ]
        ].to_string(index=False)
    )

    for target in RECALL_TARGETS:

        print(
            f"\n=== MATCHED RECALL: {target:.0%} ==="
        )

        subset = operating_points.loc[
            operating_points["target_recall"].eq(
                target
            )
        ].sort_values(
            ["specificity", "precision"],
            ascending=False,
        )

        print(
            subset[
                [
                    "model",
                    "threshold",
                    "achieved_recall",
                    "specificity",
                    "precision",
                    "true_positives",
                    "false_positives",
                ]
            ].round(6).to_string(index=False)
        )

    print("\n=== SHORTLIST PROBABILITY QUALITY ===")

    print(
        shortlist[
            [
                "model",
                "mean_predicted_probability",
                "pooled_brier_score",
                "pooled_brier_skill_score",
                "pooled_log_loss",
                "pooled_expected_calibration_error",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== PROVISIONAL DISCRIMINATION LEADER ===")

    leader = shortlist.iloc[0]

    print(f"Model: {leader['model']}")
    print(f"Family: {leader['family']}")
    print(f"Specification: {leader['specification']}")
    print(f"Class weighting: {leader['class_weight']}")
    print(f"Mean ROC-AUC: {leader['mean_roc_auc']:.6f}")

    print(
        f"Mean average precision: "
        f"{leader['mean_average_precision']:.6f}"
    )

    print(
        f"Pooled Brier score: "
        f"{leader['pooled_brier_score']:.6f}"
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

    print("\n=== OPTIMISED MODEL COMPARISON SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("All experiment checksums: PASSED")
    print("Experiment entries audited: 127")
    print("Distinct model configurations: 118")
    print("Reproduced reference entries: 9")
    print("Model-fold results audited: 635")
    print("Out-of-fold predictions audited: 3,048,000")
    print("Validation coverage per model: 100%")
    print("Metric reconciliation: PASSED")
    print("Prediction alignment: PASSED")

    print(
        f"Pareto-efficient candidates: "
        f"{len(pareto)}"
    )

    print(
        f"Candidate selection roles: "
        f"{len(roles)}"
    )

    print(
        f"Unique shortlisted candidates: "
        f"{len(shortlist)}"
    )

    print(
        f"Shortlisted prediction records: "
        f"{len(long_predictions):,}"
    )

    print(
        f"Matched recall comparisons: "
        f"{len(operating_points)}"
    )

    print("Aggregate CSV tables generated: 10")
    print("Prediction CSV files generated: 2")
    print("Metadata JSON files generated: 2")
    print("Final model selected: NO")
    print("Final threshold selected: NO")
    print("New models trained: 0")
    print("Protected test records used: 0")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Optimised model comparison: PASSED")


if __name__ == "__main__":
    main()
