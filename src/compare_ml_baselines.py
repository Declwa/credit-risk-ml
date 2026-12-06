
"""Consolidate and audit all formal credit risk baseline models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve

from src.feature_config import (
    ID_COLUMN,
    TARGET,
    N_CV_SPLITS,
    get_feature_names,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.compare_features import (
    verify_prediction_alignment,
    COMPARISON_METRICS,
)

from src.consolidate_predictions import (
    MODEL_CONFIGURATIONS,
    BASE_COLUMNS,
    load_model_predictions,
    calculate_sha256,
    get_model_paths,
)

from src.visualise_baselines import (
    verify_prediction_integrity,
)

from src.evaluation import (
    DEFAULT_THRESHOLD,
    evaluate_probabilities,
    create_calibration_table,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)

SPECIFICATIONS = ["raw", "reduced", "expanded"]

ENSEMBLE_FAMILIES = ["random_forest", "xgboost"]

ALL_MODELS = {
    name: dict(configuration)
    for name, configuration in MODEL_CONFIGURATIONS.items()
}

for family in ENSEMBLE_FAMILIES:

    for specification in SPECIFICATIONS:

        name = f"{family}_{specification}_baseline"

        ALL_MODELS[name] = {
            "family": family,
            "specification": specification,
            "class_weight": "none",
            "prefix": name,
        }


# --------------------------------------------------
# Ensemble prediction audit
# --------------------------------------------------


def load_ensemble_predictions(
    model_name,
    y,
    audit,
    folds,
):
    """Independently reconcile saved ensemble predictions."""

    if model_name not in ALL_MODELS:
        raise ValueError("Unknown model identifier.")

    configuration = ALL_MODELS[model_name]

    if configuration["family"] not in ENSEMBLE_FAMILIES:
        raise ValueError("Expected an ensemble model.")

    prediction_path = (
        PREDICTION_DIR
        / f"{model_name}_oof_predictions.csv"
    )

    fold_path = (
        TABLE_DIR
        / f"{model_name}_cv_fold_metrics.csv"
    )

    configuration_path = (
        TABLE_DIR
        / f"{model_name}_configuration.json"
    )

    for path in [
        prediction_path,
        fold_path,
        configuration_path,
    ]:

        if not path.is_file():
            raise FileNotFoundError(path)

    predictions = pd.read_csv(
        prediction_path,
        dtype={"profile_group": "uint64"},
    )

    stored = pd.read_csv(
        fold_path
    ).sort_values("fold").reset_index(drop=True)

    metadata = json.loads(
        configuration_path.read_text(
            encoding="utf-8"
        )
    )

    if metadata["model"] != model_name:
        raise ValueError("Incorrect configuration model.")

    if metadata["model_family"] != configuration["family"]:
        raise ValueError("Incorrect configuration family.")

    if metadata["specification"] != configuration["specification"]:
        raise ValueError("Incorrect feature specification.")

    if metadata["validation_folds"] != N_CV_SPLITS:
        raise ValueError("Incorrect configuration fold count.")

    if not predictions["model"].eq(model_name).all():
        raise ValueError("Incorrect prediction model.")

    if not stored["model"].eq(model_name).all():
        raise ValueError("Incorrect stored model.")

    if not stored["model_family"].eq(
        configuration["family"]
    ).all():
        raise ValueError("Incorrect stored model family.")

    if not stored["specification"].eq(
        configuration["specification"]
    ).all():
        raise ValueError("Incorrect stored specification.")

    np.testing.assert_array_equal(
        stored["fold"].to_numpy(),
        np.arange(1, N_CV_SPLITS + 1),
    )

    np.testing.assert_allclose(
        stored["threshold"],
        DEFAULT_THRESHOLD,
    )

    verify_prediction_alignment(
        predictions,
        y,
        audit,
        folds,
    )

    records = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        fold_predictions = predictions.iloc[val_idx]

        metrics = evaluate_probabilities(
            y.iloc[val_idx],
            fold_predictions["predicted_probability"],
        )

        row = stored.iloc[fold_number - 1]

        if int(row["training_records"]) != len(train_idx):
            raise ValueError("Incorrect training record count.")

        if int(row["validation_records"]) != len(val_idx):
            raise ValueError("Incorrect validation record count.")

        for metric, value in metrics.items():

            np.testing.assert_allclose(
                row[metric],
                value,
                rtol=1e-6,
                atol=1e-8,
                err_msg=(
                    f"{model_name}, fold "
                    f"{fold_number}, {metric}"
                ),
            )

        np.testing.assert_allclose(
            row["roc_auc_generalisation_gap"],
            row["training_roc_auc"] - metrics["roc_auc"],
            rtol=1e-6,
            atol=1e-8,
        )

        if not 0 <= row["training_roc_auc"] <= 1:
            raise ValueError("Invalid training ROC-AUC.")

        if row["fit_seconds"] < 0:
            raise ValueError("Invalid fitting time.")

        records.append({
            "model": model_name,
            "fold": fold_number,
            **metrics,
            "training_roc_auc": float(
                row["training_roc_auc"]
            ),
            "roc_auc_generalisation_gap": float(
                row["roc_auc_generalisation_gap"]
            ),
            "transformed_features": int(
                row["transformed_features"]
            ),
            "fit_seconds": float(
                row["fit_seconds"]
            ),
            "prediction_seconds": float(
                row["prediction_seconds"]
            ),
        })

    return (
        predictions.copy(),
        pd.DataFrame(records),
    )


# --------------------------------------------------
# Statistical baseline audit
# --------------------------------------------------


def load_statistical_predictions(
    model_name,
    y,
    audit,
    folds,
):
    """Reuse the verified Stage 5 prediction audit."""

    predictions, metrics = load_model_predictions(
        model_name,
        y,
        audit,
        folds,
    )

    _, fold_path = get_model_paths(model_name)

    stored = pd.read_csv(
        fold_path
    ).sort_values("fold").reset_index(drop=True)

    for column in [
        "transformed_features",
        "fit_seconds",
        "prediction_seconds",
    ]:

        if column in stored.columns:

            metrics[column] = stored[column].to_numpy()

        else:

            metrics[column] = np.nan

    # Stage 5 did not record training ROC-AUC.
    # Missing diagnostics are retained as missing,
    # rather than fabricated or replaced with zero.

    metrics["training_roc_auc"] = np.nan

    metrics["roc_auc_generalisation_gap"] = np.nan

    return predictions, metrics


# --------------------------------------------------
# Consolidated prediction datasets
# --------------------------------------------------


def consolidate_all_predictions(
    frames,
    expected_customers,
):
    """Create long and wide datasets with complete model coverage."""

    long_predictions = pd.concat(
        frames,
        ignore_index=True,
    )

    expected_rows = (
        expected_customers * len(ALL_MODELS)
    )

    if len(long_predictions) != expected_rows:
        raise ValueError("Incorrect prediction record count.")

    if long_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any():
        raise ValueError("Duplicate customer-model predictions.")

    if long_predictions.isna().any().any():
        raise ValueError("Missing consolidated predictions.")

    if set(long_predictions["model"]) != set(ALL_MODELS):
        raise ValueError("Unexpected model coverage.")

    counts = long_predictions.groupby(
        "model"
    ).size()

    if not counts.eq(expected_customers).all():
        raise ValueError("Incomplete predictions per model.")

    customer_coverage = long_predictions.groupby(
        ID_COLUMN
    )["model"].nunique()

    if not customer_coverage.eq(
        len(ALL_MODELS)
    ).all():
        raise ValueError("Incomplete predictions per customer.")

    for column in [
        TARGET,
        "profile_group",
        "validation_fold",
    ]:

        inconsistent = (
            long_predictions.groupby(ID_COLUMN)[column]
            .nunique()
            .gt(1)
            .any()
        )

        if inconsistent:
            raise ValueError(
                f"Inconsistent customer attribute: {column}"
            )

    wide_predictions = (
        long_predictions.pivot(
            index=BASE_COLUMNS,
            columns="model",
            values="predicted_probability",
        )
        .reset_index()
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    wide_predictions.columns.name = None

    wide_predictions = wide_predictions[
        [
            *BASE_COLUMNS,
            *ALL_MODELS.keys(),
        ]
    ]

    if len(wide_predictions) != expected_customers:
        raise ValueError("Incorrect wide dataset dimensions.")

    if not wide_predictions[ID_COLUMN].is_unique:
        raise ValueError("Duplicate wide customer records.")

    if wide_predictions.isna().any().any():
        raise ValueError("Missing wide-format probabilities.")

    probabilities = wide_predictions[
        list(ALL_MODELS)
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities outside [0, 1].")

    return long_predictions, wide_predictions


# --------------------------------------------------
# Unified model leaderboard
# --------------------------------------------------


def create_ml_leaderboard(
    long_predictions,
    fold_metrics,
):
    """Rank all models using independently audited metrics."""

    records = []

    for model_name, configuration in ALL_MODELS.items():

        predictions = long_predictions.loc[
            long_predictions["model"].eq(model_name)
        ]

        model_folds = fold_metrics.loc[
            fold_metrics["model"].eq(model_name)
        ]

        pooled = evaluate_probabilities(
            predictions[TARGET],
            predictions["predicted_probability"],
        )

        specification = configuration["specification"]

        input_features = (
            0
            if configuration["family"] == "dummy"
            else len(get_feature_names(specification))
        )

        record = {
            "model": model_name,
            "family": configuration["family"],
            "specification": specification,
            "class_weight": configuration["class_weight"],
            "input_features": input_features,
            "records": len(predictions),
            "folds": len(model_folds),
            "mean_encoded_features": (
                model_folds["transformed_features"].mean()
            ),
            "mean_training_roc_auc": (
                model_folds["training_roc_auc"].mean()
            ),
            "mean_generalisation_gap": (
                model_folds[
                    "roc_auc_generalisation_gap"
                ].mean()
            ),
            "mean_fit_seconds": (
                model_folds["fit_seconds"].mean()
            ),
        }

        for metric in COMPARISON_METRICS:

            record[f"mean_{metric}"] = float(
                model_folds[metric].mean()
            )

            record[f"std_{metric}"] = float(
                model_folds[metric].std(ddof=1)
            )

            record[f"pooled_{metric}"] = pooled[metric]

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

        records.append(record)

    leaderboard = pd.DataFrame(records)

    dummy = leaderboard.loc[
        leaderboard["model"].eq("dummy_prior")
    ].iloc[0]

    logistic = leaderboard.loc[
        leaderboard["family"].eq("logistic")
    ]

    best_logistic_auc = logistic[
        "mean_roc_auc"
    ].max()

    leaderboard["roc_auc_gain_vs_dummy"] = (
        leaderboard["mean_roc_auc"]
        - dummy["mean_roc_auc"]
    )

    leaderboard["roc_auc_gain_vs_best_logistic"] = (
        leaderboard["mean_roc_auc"]
        - best_logistic_auc
    )

    leaderboard["pooled_brier_skill_score"] = (
        1
        - leaderboard["pooled_brier_score"]
        / dummy["pooled_brier_score"]
    )

    leaderboard = leaderboard.sort_values(
        [
            "mean_roc_auc",
            "mean_average_precision",
            "input_features",
            "model",
        ],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "rank",
        np.arange(1, len(leaderboard) + 1),
    )

    return leaderboard


def create_family_summary(leaderboard):
    """Identify metric-specific leaders within each family."""

    records = []

    for family, subset in leaderboard.groupby(
        "family",
        sort=False,
    ):

        auc_leader = subset.loc[
            subset["mean_roc_auc"].idxmax()
        ]

        ap_leader = subset.loc[
            subset["mean_average_precision"].idxmax()
        ]

        brier_leader = subset.loc[
            subset["pooled_brier_score"].idxmin()
        ]

        records.append({
            "family": family,
            "configurations": len(subset),
            "best_auc_model": auc_leader["model"],
            "best_mean_roc_auc": auc_leader["mean_roc_auc"],
            "best_ap_model": ap_leader["model"],
            "best_mean_average_precision": (
                ap_leader["mean_average_precision"]
            ),
            "best_brier_model": brier_leader["model"],
            "lowest_pooled_brier_score": (
                brier_leader["pooled_brier_score"]
            ),
            "highest_pooled_brier_skill_score": (
                subset["pooled_brier_skill_score"].max()
            ),
        })

    return pd.DataFrame(records).sort_values(
        "best_mean_roc_auc",
        ascending=False,
    ).reset_index(drop=True)


# --------------------------------------------------
# Paired model-family comparisons
# --------------------------------------------------


def create_family_paired_comparisons(fold_metrics):
    """Compare unweighted model families within identical folds."""

    metrics = [
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
        "recall",
        "specificity",
        "f1",
        "mcc",
    ]

    records = []

    for specification in SPECIFICATIONS:

        logistic = f"logistic_{specification}_unweighted"

        forest = f"random_forest_{specification}_baseline"

        xgboost = f"xgboost_{specification}_baseline"

        pairs = [
            (forest, logistic),
            (xgboost, logistic),
            (xgboost, forest),
        ]

        for candidate_name, reference_name in pairs:

            candidate = (
                fold_metrics.loc[
                    fold_metrics["model"].eq(candidate_name)
                ]
                .set_index("fold")
                .sort_index()
            )

            reference = (
                fold_metrics.loc[
                    fold_metrics["model"].eq(reference_name)
                ]
                .set_index("fold")
                .sort_index()
            )

            if not candidate.index.equals(reference.index):
                raise ValueError("Paired fold assignments differ.")

            if len(candidate) != N_CV_SPLITS:
                raise ValueError("Incomplete paired folds.")

            for metric in metrics:

                difference = (
                    candidate[metric] - reference[metric]
                )

                improvement = (
                    -difference
                    if metric in ["brier_score", "log_loss"]
                    else difference
                )

                records.append({
                    "specification": specification,
                    "candidate": candidate_name,
                    "reference": reference_name,
                    "metric": metric,
                    "candidate_mean": float(
                        candidate[metric].mean()
                    ),
                    "reference_mean": float(
                        reference[metric].mean()
                    ),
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
# Matched operating-point comparison
# --------------------------------------------------


def evaluate_at_target_recall(
    y,
    probabilities,
    target_recall,
):
    """Find a descriptive threshold reaching target recall."""

    if not 0 < target_recall <= 1:
        raise ValueError("Target recall must be in (0, 1].")

    fpr, tpr, thresholds = roc_curve(
        y,
        probabilities,
        drop_intermediate=False,
    )

    valid = np.flatnonzero(
        (tpr >= target_recall)
        & np.isfinite(thresholds)
        & (thresholds >= 0)
        & (thresholds <= 1)
    )

    if len(valid) == 0:
        raise ValueError("No eligible threshold found.")

    # First minimise false-positive rate,
    # then prefer the highest eligible threshold.

    selected = min(
        valid,
        key=lambda index: (
            fpr[index],
            -thresholds[index],
        ),
    )

    threshold = float(thresholds[selected])

    metrics = evaluate_probabilities(
        y,
        probabilities,
        threshold=threshold,
    )

    if metrics["recall"] + 1e-12 < target_recall:
        raise ValueError("Target recall was not achieved.")

    return {
        "target_recall": target_recall,
        "achieved_recall": metrics["recall"],
        "threshold": threshold,
        "specificity": metrics["specificity"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "false_positive_rate": metrics["false_positive_rate"],
        "predicted_positive_rate": metrics[
            "predicted_positive_rate"
        ],
        "true_positives": metrics["true_positives"],
        "false_positives": metrics["false_positives"],
        "false_negatives": metrics["false_negatives"],
        "true_negatives": metrics["true_negatives"],
    }


def create_matched_recall_comparison(wide_predictions):
    """Compare models at approximately equivalent sensitivity."""

    records = []

    y = wide_predictions[TARGET]

    for model_name in ALL_MODELS:

        if model_name == "dummy_prior":
            continue

        probabilities = wide_predictions[model_name]

        for target in [0.40, 0.60, 0.80]:

            result = evaluate_at_target_recall(
                y,
                probabilities,
                target_recall=target,
            )

            records.append({
                "model": model_name,
                "family": ALL_MODELS[model_name]["family"],
                "specification": ALL_MODELS[model_name][
                    "specification"
                ],
                "class_weight": ALL_MODELS[model_name][
                    "class_weight"
                ],
                **result,
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# Calibration and prediction correlations
# --------------------------------------------------


def create_ml_calibration(wide_predictions):

    records = []

    for model_name in ALL_MODELS:

        table = create_calibration_table(
            wide_predictions[TARGET],
            wide_predictions[model_name],
        )

        table.insert(0, "model", model_name)

        records.append(table)

    return pd.concat(
        records,
        ignore_index=True,
    )


def create_ml_correlations(wide_predictions):

    return wide_predictions[
        list(ALL_MODELS)
    ].corr(method="spearman")


# --------------------------------------------------
# Reproducibility metadata
# --------------------------------------------------


def create_comparison_metadata(
    long_predictions,
    wide_predictions,
    fold_metrics,
    exported_files,
):

    sources = {}

    for model_name in ALL_MODELS:

        if model_name in MODEL_CONFIGURATIONS:

            prediction_path, fold_path = get_model_paths(
                model_name
            )

        else:

            prediction_path = (
                PREDICTION_DIR
                / f"{model_name}_oof_predictions.csv"
            )

            fold_path = (
                TABLE_DIR
                / f"{model_name}_cv_fold_metrics.csv"
            )

        source = {
            "prediction_file": (
                prediction_path.relative_to(PROJECT_ROOT)
                .as_posix()
            ),
            "prediction_sha256": calculate_sha256(
                prediction_path
            ),
            "fold_metrics_sha256": calculate_sha256(
                fold_path
            ),
        }

        if model_name not in MODEL_CONFIGURATIONS:

            configuration_path = (
                TABLE_DIR
                / f"{model_name}_configuration.json"
            )

            source["configuration_sha256"] = (
                calculate_sha256(configuration_path)
            )

        sources[model_name] = source

    outputs = {}

    for path in exported_files:

        outputs[
            path.relative_to(PROJECT_ROOT).as_posix()
        ] = {
            "sha256": calculate_sha256(path),
            "size_bytes": path.stat().st_size,
        }

    return {
        "dataset": "development",
        "model_configurations": len(ALL_MODELS),
        "customers": len(wide_predictions),
        "prediction_records": len(long_predictions),
        "model_fold_records": len(fold_metrics),
        "validation_folds": N_CV_SPLITS,
        "reference_threshold": DEFAULT_THRESHOLD,
        "primary_metric": "mean_roc_auc",
        "matched_recall_targets": [0.4, 0.6, 0.8],
        "matched_recall_analysis": (
            "Descriptive development-only analysis"
        ),
        "protected_test_records_used": 0,
        "partition_lock_sha256": calculate_sha256(
            TABLE_DIR / "partition_lock.json"
        ),
        "cv_lock_sha256": calculate_sha256(
            TABLE_DIR / "cv_lock.json"
        ),
        "sources": sources,
        "outputs": outputs,
    }


# --------------------------------------------------
# Main comparison
# --------------------------------------------------


def main():

    print("\n=== UNIFIED MACHINE LEARNING BASELINE COMPARISON ===")

    verify_prediction_integrity()

    X, y, groups, audit = load_modelling_data()

    folds = load_frozen_cv_folds(
        X, y, groups, audit
    )

    print(f"Development customers: {len(X):,}")
    print(f"Expected configurations: {len(ALL_MODELS)}")

    prediction_frames = []

    fold_frames = []

    print("\n=== INDIVIDUAL MODEL AUDIT ===")

    for model_name in ALL_MODELS:

        loader = (
            load_statistical_predictions
            if model_name in MODEL_CONFIGURATIONS
            else load_ensemble_predictions
        )

        predictions, metrics = loader(
            model_name,
            y,
            audit,
            folds,
        )

        prediction_frames.append(predictions)

        fold_frames.append(metrics)

        print(
            f"{model_name}: "
            f"{len(predictions):,} predictions | "
            f"{len(metrics)} folds | VERIFIED"
        )

    long_predictions, wide_predictions = (
        consolidate_all_predictions(
            prediction_frames,
            expected_customers=len(X),
        )
    )

    fold_metrics = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    if len(fold_metrics) != 65:
        raise ValueError("Expected 65 model-fold results.")

    if fold_metrics.duplicated(
        ["model", "fold"]
    ).any():
        raise ValueError("Duplicate model-fold results.")

    leaderboard = create_ml_leaderboard(
        long_predictions,
        fold_metrics,
    )

    family_summary = create_family_summary(
        leaderboard
    )

    paired = create_family_paired_comparisons(
        fold_metrics
    )

    matched_recall = create_matched_recall_comparison(
        wide_predictions
    )

    calibration = create_ml_calibration(
        wide_predictions
    )

    correlations = create_ml_correlations(
        wide_predictions
    )

    assert len(leaderboard) == 13

    assert len(family_summary) == 4

    assert len(paired) == 72

    assert len(matched_recall) == 36

    assert correlations.shape == (13, 13)

    assert long_predictions.shape == (312000, 7)

    assert wide_predictions.shape == (24000, 17)

    # --------------------------------------------------
    # Export consolidated results
    # --------------------------------------------------

    outputs = {
        TABLE_DIR / "ml_baseline_leaderboard.csv":
            leaderboard,

        TABLE_DIR / "ml_baseline_family_summary.csv":
            family_summary,

        TABLE_DIR / "ml_baseline_all_fold_metrics.csv":
            fold_metrics,

        TABLE_DIR / "ml_baseline_paired_comparisons.csv":
            paired,

        TABLE_DIR / "ml_baseline_matched_recall.csv":
            matched_recall,

        TABLE_DIR / "ml_baseline_calibration.csv":
            calibration,

        PREDICTION_DIR / "ml_baseline_predictions_long.csv":
            long_predictions,

        PREDICTION_DIR / "ml_baseline_predictions_wide.csv":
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
        TABLE_DIR / "ml_baseline_prediction_correlations.csv"
    )

    correlations.to_csv(
        correlation_path,
        index_label="model",
    )

    exported_files.append(correlation_path)

    metadata = create_comparison_metadata(
        long_predictions,
        wide_predictions,
        fold_metrics,
        exported_files,
    )

    metadata_path = (
        TABLE_DIR / "ml_baseline_metadata.json"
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
    # Display comparative results
    # --------------------------------------------------

    print("\n=== UNIFIED MODEL LEADERBOARD ===")

    print(
        leaderboard[
            [
                "rank",
                "model",
                "mean_roc_auc",
                "std_roc_auc",
                "mean_average_precision",
                "pooled_brier_score",
                "pooled_brier_skill_score",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== MODEL FAMILY SUMMARY ===")

    print(
        family_summary[
            [
                "family",
                "configurations",
                "best_mean_roc_auc",
                "best_mean_average_precision",
                "lowest_pooled_brier_score",
                "highest_pooled_brier_skill_score",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== ENSEMBLE GENERALISATION AND COMPLEXITY ===")

    ensembles = leaderboard.loc[
        leaderboard["family"].isin(ENSEMBLE_FAMILIES)
    ]

    print(
        ensembles[
            [
                "model",
                "mean_training_roc_auc",
                "mean_roc_auc",
                "mean_generalisation_gap",
                "mean_encoded_features",
                "mean_fit_seconds",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== CLASSIFICATION PERFORMANCE AT THRESHOLD 0.5 ===")

    print(
        leaderboard[
            [
                "model",
                "mean_precision",
                "mean_recall",
                "mean_specificity",
                "mean_f1",
                "mean_mcc",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== MATCHED RECALL COMPARISON: TARGET 60% ===")

    matched_display = matched_recall.loc[
        matched_recall["target_recall"].eq(0.60)
    ].sort_values(
        ["specificity", "precision"],
        ascending=False,
    )

    print(
        matched_display[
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

    print("\n=== PAIRED ROC-AUC COMPARISONS ===")

    print(
        paired.loc[
            paired["metric"].eq("roc_auc"),
            [
                "candidate",
                "reference",
                "mean_difference",
                "std_difference",
                "folds_improved",
                "folds_worsened",
            ],
        ].round(6).to_string(index=False)
    )

    print("\n=== PROBABILITY QUALITY ===")

    print(
        leaderboard[
            [
                "model",
                "mean_predicted_probability",
                "calibration_gap",
                "pooled_brier_score",
                "pooled_expected_calibration_error",
            ]
        ].round(6).to_string(index=False)
    )

    print("\n=== EXPORTED FILES ===")

    for path in [
        *exported_files,
        metadata_path,
    ]:

        print(path.relative_to(PROJECT_ROOT))

    print("\n=== CONSOLIDATED DATASET DIMENSIONS ===")

    print(f"Long predictions: {long_predictions.shape}")

    print(f"Wide predictions: {wide_predictions.shape}")

    print(f"Model-fold results: {len(fold_metrics)}")

    print(f"Paired comparisons: {len(paired)}")

    print(f"Matched recall comparisons: {len(matched_recall)}")

    print("\n=== MACHINE LEARNING COMPARISON SUMMARY ===")

    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Model families compared: 4")
    print("Configurations audited: 13")
    print("Development customers: 24,000")
    print("Total out-of-fold predictions: 312,000")
    print("Model-fold results audited: 65")
    print("Validation coverage per model: 100%")
    print("Missing predictions: 0")
    print("Duplicate customer-model pairs: 0")
    print("Metric reconciliation: PASSED")
    print("Prediction alignment: PASSED")
    print("Paired comparison records: 72")
    print("Matched recall comparison records: 36")
    print("Aggregate CSV tables generated: 7")
    print("Prediction CSV files generated: 2")
    print("Metadata JSON files generated: 1")
    print("New models trained: 0")
    print("Protected test records used: 0")
    print("Machine learning baseline comparison: PASSED")


if __name__ == "__main__":
    main()
