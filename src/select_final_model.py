
"""Select the final model and freeze an illustrative decision policy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import evaluate_probabilities
from src.feature_config import TARGET
from src.consolidate_predictions import calculate_sha256
from src.calibration_cv import verify_calibration_integrity
from src.calibration_training import load_candidate_configurations

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
PREDICTIONS = ROOT / "data/processed/predictions"

SELECTED_MODEL = "xgboost_expanded_unweighted_slow_learning"
SELECTED_METHOD = "uncalibrated"
PRIMARY_COST_RATIO = 5
COST_RATIOS = [1, 2, 5, 10]

DECISION_PATH = TABLES / "final_model_decision.json"


def verify_inputs():
    verify_calibration_integrity()

    metadata_path = TABLES / "calibration_experiment_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata["protected_test_records_used"] != 0:
        raise ValueError("Unexpected test dataset usage.")

    for filename, checksum in metadata["dependencies"].items():
        if calculate_sha256(TABLES / filename) != checksum:
            raise ValueError(f"Dependency mismatch: {filename}")

    for filename, details in metadata["outputs"].items():
        if calculate_sha256(ROOT / filename) != details["sha256"]:
            raise ValueError(f"Checksum mismatch: {filename}")

    print("Calibration experiment integrity: PASSED")


def evaluate_cost(y, probabilities, threshold, ratio):
    metrics = evaluate_probabilities(y, probabilities, threshold)

    cost = (
        metrics["false_positives"]
        + ratio * metrics["false_negatives"]
    )

    return {
        "cost_ratio": ratio,
        "threshold": float(threshold),
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "precision": metrics["precision"],
        "true_positives": metrics["true_positives"],
        "false_positives": metrics["false_positives"],
        "false_negatives": metrics["false_negatives"],
        "true_negatives": metrics["true_negatives"],
        "total_cost": int(cost),
        "cost_per_customer": float(cost / len(y)),
    }


def compare_thresholds(y, probabilities):
    records = []

    for ratio in COST_RATIOS:

        theoretical = 1 / (1 + ratio)

        thresholds = np.unique(
            np.append(np.linspace(0, 1, 201), theoretical)
        )

        results = pd.DataFrame([
            evaluate_cost(y, probabilities, t, ratio)
            for t in thresholds
        ])

        optimum = results.sort_values(
            ["total_cost", "threshold"],
            ascending=[True, False],
        ).iloc[0].to_dict()

        for policy, threshold in [
            ("default_0.5", 0.5),
            ("theoretical", theoretical),
            ("empirical_optimum", optimum["threshold"]),
        ]:
            records.append({
                "policy": policy,
                **evaluate_cost(
                    y, probabilities, threshold, ratio
                ),
            })

    return pd.DataFrame(records)


def main():
    print("\n=== FINAL MODEL AND THRESHOLD SELECTION ===")

    if DECISION_PATH.exists():
        raise FileExistsError(
            "Final decision already frozen. Do not overwrite."
        )

    verify_inputs()

    leaderboard = pd.read_csv(
        TABLES / "calibration_experiment_leaderboard.csv"
    )

    selected_name = f"{SELECTED_MODEL}__{SELECTED_METHOD}"

    selected = leaderboard.loc[
        leaderboard["model"].eq(selected_name)
    ].iloc[0]

    predictions = pd.read_csv(
        PREDICTIONS / "calibration_predictions_wide.csv"
    )

    y = predictions[TARGET].to_numpy()
    probabilities = predictions[selected_name].to_numpy()

    assert len(y) == 24000
    assert y.sum() == 5308

    metrics = evaluate_probabilities(y, probabilities)

    np.testing.assert_allclose(
        metrics["brier_score"],
        selected["pooled_brier_score"],
        rtol=1e-6,
    )

    comparison = compare_thresholds(y, probabilities)

    primary = comparison.loc[
        comparison["cost_ratio"].eq(PRIMARY_COST_RATIO)
        & comparison["policy"].eq("theoretical")
    ].iloc[0]

    reference = comparison.loc[
        comparison["cost_ratio"].eq(PRIMARY_COST_RATIO)
        & comparison["policy"].eq("default_0.5")
    ].iloc[0]

    threshold = float(primary["threshold"])

    savings = 100 * (
        reference["total_cost"] - primary["total_cost"]
    ) / reference["total_cost"]

    candidate = next(
        item for item in load_candidate_configurations()
        if item["model"] == SELECTED_MODEL
    )

    comparison_path = TABLES / "commercial_threshold_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    decision = {
        "model": SELECTED_MODEL,
        "family": candidate["family"],
        "specification": candidate["specification"],
        "calibration_method": SELECTED_METHOD,
        "configuration": candidate["configuration"],
        "selection_reason": (
            "Strongest observed discrimination and near-best "
            "Brier score without additional calibration complexity."
        ),
        "threshold_policy": "theoretical_cost_based",
        "threshold": threshold,
        "false_positive_cost": 1,
        "false_negative_cost": PRIMARY_COST_RATIO,
        "costs_are_hypothetical": True,
        "development_metrics": {
            "mean_roc_auc": float(selected["mean_roc_auc"]),
            "pooled_brier_score": float(metrics["brier_score"]),
            "pooled_log_loss": float(metrics["log_loss"]),
            "threshold_metrics": evaluate_cost(
                y, probabilities, threshold, PRIMARY_COST_RATIO
            ),
        },
        "calibration_metadata_sha256": calculate_sha256(
            TABLES / "calibration_experiment_metadata.json"
        ),
        "threshold_comparison_sha256": calculate_sha256(
            comparison_path
        ),
        "final_model_selected": True,
        "final_threshold_selected": True,
        "final_model_fitted": False,
        "protected_test_records_used": 0,
    }

    # Strict JSON round-trip to convert NumPy scalar values.
    with DECISION_PATH.open("x", encoding="utf-8") as file:
        json.dump(decision, file, indent=4, allow_nan=False)
        file.write("\n")

    print("\n=== COMMERCIAL THRESHOLD COMPARISON ===")
    print(comparison.round(6).to_string(index=False))

    print("\n=== FROZEN FINAL DECISION ===")
    print(f"Model: {SELECTED_MODEL}")
    print(f"Calibration: {SELECTED_METHOD}")
    print(f"Cost ratio: {PRIMARY_COST_RATIO}:1")
    print(f"Selected threshold: {threshold:.6f}")
    print(f"Recall: {primary['recall']:.4f}")
    print(f"Specificity: {primary['specificity']:.4f}")
    print(f"Cost at threshold 0.5: {reference['total_cost']:.0f}")
    print(f"Cost at selected threshold: {primary['total_cost']:.0f}")
    print(f"Illustrative cost reduction: {savings:.2f}%")
    print("Final decision frozen: YES")
    print("New models trained: 0")
    print("Protected test records used: 0")
    print("Final model selection: PASSED")


if __name__ == "__main__":
    main()
