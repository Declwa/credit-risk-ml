
"""Fit the frozen final model and evaluate the protected test set."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_config import RAW_FEATURES, TARGET, ID_COLUMN
from src.cross_validation import load_modelling_data
from src.calibration_training import fit_candidate_model
from src.model_training import extract_positive_probabilities
from src.evaluation import evaluate_probabilities, create_calibration_table
from src.calibration import calculate_calibration_diagnostics
from src.select_final_model import verify_inputs
from src.consolidate_predictions import calculate_sha256
from src.baseline_xgboost import make_json_safe

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
MODELS = ROOT / "outputs/models"
DATA = ROOT / "data/processed"
PREDICTIONS = DATA / "predictions"

DECISION_PATH = TABLES / "final_model_decision.json"
RESULT_PATH = TABLES / "final_test_metadata.json"
MODEL_PATH = MODELS / "final_xgboost.joblib"


def main():
    print("\n=== FINAL MODEL AND PROTECTED TEST EVALUATION ===")

    if RESULT_PATH.exists() or MODEL_PATH.exists():
        raise FileExistsError(
            "Final evaluation artefacts already exist. "
            "Do not repeat test evaluation unnecessarily."
        )

    verify_inputs()

    decision = json.loads(
        DECISION_PATH.read_text(encoding="utf-8")
    )

    if not (
        decision["final_model_selected"]
        and decision["final_threshold_selected"]
        and decision["protected_test_records_used"] == 0
        and decision["calibration_method"] == "uncalibrated"
    ):
        raise ValueError("Invalid frozen decision.")

    comparison_path = TABLES / "commercial_threshold_comparison.csv"

    if calculate_sha256(comparison_path) != decision[
        "threshold_comparison_sha256"
    ]:
        raise ValueError("Threshold comparison checksum mismatch.")

    if calculate_sha256(
        TABLES / "calibration_experiment_metadata.json"
    ) != decision["calibration_metadata_sha256"]:
        raise ValueError("Calibration metadata checksum mismatch.")

    decision_hash = calculate_sha256(DECISION_PATH)

    threshold = decision["threshold"]
    fp_cost = decision["false_positive_cost"]
    fn_cost = decision["false_negative_cost"]

    candidate = {
        "model": decision["model"],
        "family": decision["family"],
        "specification": decision["specification"],
        "class_weight": "none",
        "configuration": decision["configuration"],
    }

    # Fit using development data only.
    X, y, groups, audit = load_modelling_data()

    pipeline, parameters, fit_seconds = fit_candidate_model(
        candidate, X, y
    )

    MODELS.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    print(f"Development training records: {len(X):,}")
    print(f"Final model fitting time: {fit_seconds:.2f}s")
    print("Final model saved: YES")

    # Only now load the protected test observations.
    test = pd.read_csv(DATA / "test.csv")

    manifest = pd.read_csv(
        DATA / "split_manifest.csv",
        dtype={"profile_group": "uint64"},
    )

    test_manifest = manifest.loc[
        manifest["partition"].eq("test"),
        [ID_COLUMN, "profile_group"],
    ]

    test = test.merge(
        test_manifest,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )

    if len(test) != 6000 or test["profile_group"].isna().any():
        raise ValueError("Invalid protected test partition.")

    if set(test["profile_group"]) & set(groups):
        raise ValueError("Financial profile leakage detected.")

    X_test = test[RAW_FEATURES]
    y_test = test[TARGET]

    probabilities = extract_positive_probabilities(
        pipeline, X_test
    )

    # Confirm that the saved model reproduces predictions.
    restored = joblib.load(MODEL_PATH)

    np.testing.assert_allclose(
        extract_positive_probabilities(restored, X_test),
        probabilities,
        rtol=1e-9,
        atol=1e-12,
    )

    records = []

    for policy, cutoff in [
        ("default_0.5", 0.5),
        ("frozen_cost_based", threshold),
    ]:
        metrics = evaluate_probabilities(
            y_test, probabilities, cutoff
        )

        cost = (
            fp_cost * metrics["false_positives"]
            + fn_cost * metrics["false_negatives"]
        )

        records.append({
            "policy": policy,
            **metrics,
            "total_cost": cost,
            "cost_per_customer": cost / len(test),
        })

    results = pd.DataFrame(records)

    diagnostics = calculate_calibration_diagnostics(
        y_test, probabilities
    )

    reliability = create_calibration_table(
        y_test, probabilities
    )

    predictions = test[
        [ID_COLUMN, "profile_group", TARGET]
    ].copy()

    predictions["predicted_probability"] = probabilities
    predictions["predicted_class"] = (
        probabilities >= threshold
    ).astype(int)

    outputs = {
        TABLES / "final_test_metrics.csv": results,
        TABLES / "final_test_calibration.csv": reliability,
        TABLES / "final_test_diagnostics.csv": pd.DataFrame(
            [diagnostics]
        ),
        PREDICTIONS / "final_test_predictions.csv": predictions,
    }

    for path, frame in outputs.items():
        frame.to_csv(path, index=False)

    if calculate_sha256(DECISION_PATH) != decision_hash:
        raise ValueError("Frozen decision changed.")

    metadata = {
        "model": decision["model"],
        "calibration_method": "uncalibrated",
        "training_records": len(X),
        "test_records": len(test),
        "test_defaults": int(y_test.sum()),
        "threshold": threshold,
        "false_positive_cost": fp_cost,
        "false_negative_cost": fn_cost,
        "costs_are_hypothetical": True,
        "fit_seconds": fit_seconds,
        "parameters": parameters,
        "decision_sha256": decision_hash,
        "model_sha256": calculate_sha256(MODEL_PATH),
        "outputs": {
            path.relative_to(ROOT).as_posix():
                calculate_sha256(path)
            for path in outputs
        },
        "final_model_fitted": True,
        "protected_test_evaluated": True,
        "model_reselected_using_test": False,
        "threshold_changed_using_test": False,
    }

    with RESULT_PATH.open("x", encoding="utf-8") as file:
        json.dump(
            make_json_safe(metadata),
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n=== PROTECTED TEST PERFORMANCE ===")

    print(results[[
        "policy", "threshold", "roc_auc",
        "average_precision", "accuracy", "precision",
        "recall", "specificity", "f1", "brier_score",
        "log_loss", "total_cost",
    ]].round(6).to_string(index=False))

    print("\n=== CONFUSION COUNTS ===")

    print(results[[
        "policy", "true_positives", "false_positives",
        "false_negatives", "true_negatives",
    ]].to_string(index=False))

    print("\n=== CALIBRATION DIAGNOSTICS ===")

    for metric in [
        "observed_default_rate",
        "mean_predicted_probability",
        "expected_calibration_error",
        "calibration_in_the_large",
        "calibration_slope",
    ]:
        print(f"{metric}: {diagnostics[metric]:.6f}")

    baseline_cost = results.iloc[0]["total_cost"]
    selected_cost = results.iloc[1]["total_cost"]

    savings = 100 * (
        baseline_cost - selected_cost
    ) / baseline_cost

    print("\n=== FINAL EVALUATION SUMMARY ===")
    print(f"Test customers: {len(test):,}")
    print(f"Test defaults: {int(y_test.sum()):,}")
    print(f"Frozen threshold: {threshold:.6f}")
    print(f"Illustrative cost reduction: {savings:.2f}%")
    print("Final model fits: 1")
    print("Model serialisation: PASSED")
    print("Financial profile separation: PASSED")
    print("Frozen decision integrity: PASSED")
    print("Final protected test evaluation: PASSED")


if __name__ == "__main__":
    main()
