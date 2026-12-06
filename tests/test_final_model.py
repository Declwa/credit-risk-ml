"""Essential regression tests for the final credit risk model."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_config import RAW_FEATURES, TARGET
from src.consolidate_predictions import calculate_sha256
from src.evaluation import evaluate_probabilities
from src.calibration_cv import verify_calibration_integrity

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
DATA = ROOT / "data/processed"
FIGURES = ROOT / "outputs/figures"
MODEL_PATH = ROOT / "outputs/models/final_xgboost.joblib"


@pytest.fixture(scope="module")
def decision():
    return json.loads(
        (TABLES / "final_model_decision.json")
        .read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def metadata():
    return json.loads(
        (TABLES / "final_test_metadata.json")
        .read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(
        DATA / "predictions/final_test_predictions.csv",
        dtype={"profile_group": "uint64"},
    )


def test_calibration_integrity():
    verify_calibration_integrity()


def test_calibration_experiment():
    results = pd.read_csv(
        TABLES / "calibration_experiment_leaderboard.csv"
    )

    assert len(results) == 30
    assert results["base_model"].nunique() == 10
    assert results["model"].is_unique


def test_frozen_decision(decision):
    assert decision["model"] == (
        "xgboost_expanded_unweighted_slow_learning"
    )
    assert decision["calibration_method"] == "uncalibrated"
    assert decision["threshold"] == pytest.approx(1 / 6)
    assert decision["false_negative_cost"] == 5
    assert decision["protected_test_records_used"] == 0


def test_decision_integrity(metadata):
    assert calculate_sha256(
        TABLES / "final_model_decision.json"
    ) == metadata["decision_sha256"]


def test_model_integrity(metadata):
    assert MODEL_PATH.is_file()
    assert calculate_sha256(MODEL_PATH) == metadata["model_sha256"]


def test_evaluation_output_integrity(metadata):
    for filename, checksum in metadata["outputs"].items():
        assert calculate_sha256(ROOT / filename) == checksum


def test_test_prediction_coverage(predictions):
    assert len(predictions) == 6000
    assert predictions["customer_id"].is_unique
    assert predictions[TARGET].sum() == 1328
    assert not predictions.isna().any().any()
    assert predictions["predicted_probability"].between(0, 1).all()


def test_partition_separation(predictions):
    manifest = pd.read_csv(
        DATA / "split_manifest.csv",
        dtype={"profile_group": "uint64"},
    )

    development_groups = set(
        manifest.loc[
            manifest["partition"].eq("development"),
            "profile_group",
        ]
    )

    assert not development_groups.intersection(
        predictions["profile_group"]
    )


def test_saved_model_predictions(predictions):
    pipeline = joblib.load(MODEL_PATH)

    test = pd.read_csv(DATA / "test.csv")

    aligned = predictions.merge(
        test[["customer_id", *RAW_FEATURES]],
        on="customer_id",
        validate="one_to_one",
    )

    assert len(aligned) == 6000

    actual = pipeline.predict_proba(
        aligned[RAW_FEATURES]
    )[:, 1]

    np.testing.assert_allclose(
        actual,
        aligned["predicted_probability"],
        rtol=1e-6,
        atol=1e-8,
    )


def test_final_performance(predictions, decision):
    metrics = evaluate_probabilities(
        predictions[TARGET],
        predictions["predicted_probability"],
        decision["threshold"],
    )

    assert metrics["roc_auc"] == pytest.approx(
        0.790061, abs=1e-6
    )

    assert metrics["brier_score"] == pytest.approx(
        0.133825, abs=1e-6
    )

    assert metrics["true_positives"] == 995
    assert metrics["false_positives"] == 1582
    assert metrics["false_negatives"] == 333
    assert metrics["true_negatives"] == 3090


def test_commercial_costs():
    results = pd.read_csv(
        TABLES / "final_test_metrics.csv"
    ).set_index("policy")

    baseline = results.loc["default_0.5", "total_cost"]
    selected = results.loc["frozen_cost_based", "total_cost"]

    assert baseline == 4372
    assert selected == 3247
    assert 100 * (1 - selected / baseline) == pytest.approx(
        25.73, abs=0.01
    )


def test_shap_results():
    importance = pd.read_csv(
        TABLES / "final_shap_importance.csv"
    )

    assert len(importance) == 95
    assert importance["mean_absolute_shap"].ge(0).all()
    assert importance["mean_absolute_shap"].is_monotonic_decreasing

    assert importance.iloc[0]["feature"] == (
        "numerical__recent_delinquency"
    )


def test_fairness_results():
    results = pd.read_csv(
        TABLES / "final_fairness_metrics.csv"
    )

    assert len(results) == 16
    assert results["adequate_sample"].sum() == 11

    assert results.groupby(
        "attribute"
    )["customers"].sum().eq(6000).all()

    assert results.groupby(
        "attribute"
    )["defaults"].sum().eq(1328).all()


@pytest.mark.parametrize("filename", [
    "44_shap_feature_importance.png",
    "45_shap_beeswarm.png",
    "46_demographic_fairness.png",
])
def test_final_figures(filename):
    path = FIGURES / filename

    assert path.is_file()
    assert path.stat().st_size > 0

    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"


def test_final_evaluation_status(metadata):
    assert metadata["final_model_fitted"] is True
    assert metadata["protected_test_evaluated"] is True
    assert metadata["model_reselected_using_test"] is False
    assert metadata["threshold_changed_using_test"] is False