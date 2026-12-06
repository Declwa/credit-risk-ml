
"""Tests for baseline statistical modelling and prediction integrity."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone

from src.feature_config import (
    RAW_FEATURES,
    ID_COLUMN,
    TARGET,
)

from src.evaluation import (
    evaluate_probabilities,
    validate_evaluation_inputs,
    create_calibration_table,
    calculate_expected_calibration_error,
    summarise_fold_metrics,
    compare_thresholds,
)

from src.baseline_dummy import (
    run_dummy_baseline,
    create_oof_predictions,
    verify_dummy_results,
)

from src.baseline_logistic import (
    build_logistic_model,
    summarise_coefficients,
)

from src.compare_features import (
    verify_prediction_alignment,
    load_raw_baseline,
    create_paired_comparison,
    rank_specifications,
)

from src.compare_class_weights import (
    calculate_fold_class_weights,
    load_unweighted_results,
    create_paired_weight_comparison,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.consolidate_predictions import (
    MODEL_CONFIGURATIONS,
    get_model_paths,
    load_model_predictions,
    create_long_predictions,
    create_wide_predictions,
    create_model_leaderboard,
    create_prediction_correlations,
)

from src.visualise_baselines import (
    FIGURE_FILES,
    verify_prediction_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------


@pytest.fixture
def synthetic_predictions():

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    probabilities = np.array([
        0.1, 0.2, 0.4, 0.7,
        0.3, 0.6, 0.8, 0.9,
    ])

    return y, probabilities


@pytest.fixture(scope="module")
def modelling_data():
    return load_modelling_data()


@pytest.fixture(scope="module")
def frozen_folds(modelling_data):

    X, y, groups, audit = modelling_data

    return load_frozen_cv_folds(
        X, y, groups, audit
    )


@pytest.fixture(scope="module")
def leaderboard():

    return pd.read_csv(
        TABLE_DIR / "baseline_leaderboard.csv"
    )


@pytest.fixture(scope="module")
def long_predictions():

    return pd.read_csv(
        PREDICTION_DIR / "baseline_predictions_long.csv",
        dtype={"profile_group": "uint64"},
    )


@pytest.fixture(scope="module")
def wide_predictions():

    return pd.read_csv(
        PREDICTION_DIR / "baseline_predictions_wide.csv",
        dtype={"profile_group": "uint64"},
    )


@pytest.fixture(scope="module")
def fold_metrics():

    return pd.read_csv(
        TABLE_DIR / "baseline_all_fold_metrics.csv"
    )


# --------------------------------------------------
# Statistical evaluation
# --------------------------------------------------


def test_perfect_prediction_metrics():

    y = np.array([0, 0, 1, 1])

    result = evaluate_probabilities(y, y)

    for metric in [
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "mcc",
    ]:
        assert result[metric] == pytest.approx(1)

    assert result["brier_score"] == 0

    assert result["expected_calibration_error"] == 0


def test_constant_probability_metrics():

    y = np.array([0, 0, 0, 1])

    result = evaluate_probabilities(
        y,
        np.full(4, 0.25),
    )

    assert result["roc_auc"] == pytest.approx(0.5)

    assert result["average_precision"] == pytest.approx(
        0.25
    )

    assert result["accuracy"] == pytest.approx(0.75)

    assert result["recall"] == 0

    assert result["specificity"] == 1

    assert result["brier_score"] == pytest.approx(
        0.1875
    )

    assert result["expected_calibration_error"] == 0


def test_imperfect_prediction_metrics(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    result = evaluate_probabilities(y, p)

    assert result["roc_auc"] == pytest.approx(
        0.8125
    )

    assert result["average_precision"] == pytest.approx(
        0.8541666667
    )

    assert result["brier_score"] == pytest.approx(
        0.175
    )

    assert result["accuracy"] == pytest.approx(0.75)

    assert result["mcc"] == pytest.approx(0.5)

    assert result["expected_calibration_error"] == (
        pytest.approx(0.3)
    )


def test_confusion_matrix_reconciliation(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    result = evaluate_probabilities(y, p)

    assert result["true_negatives"] == 3
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_positives"] == 3


@pytest.mark.parametrize(
    "y, p",
    [
        ([], []),
        ([0, 1], [0.2]),
        ([0, 0], [0.1, 0.2]),
        ([0, 2], [0.1, 0.2]),
        ([0, 1], [-0.1, 0.5]),
        ([0, 1], [0.1, 1.1]),
        ([0, 1], [np.nan, 0.5]),
        ([0, 1], [np.inf, 0.5]),
        ([0, np.nan], [0.1, 0.5]),
        ([[0], [1]], [0.1, 0.5]),
    ],
)
def test_invalid_evaluation_inputs(y, p):

    with pytest.raises(ValueError):

        validate_evaluation_inputs(y, p)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan],
)
def test_invalid_threshold(
    synthetic_predictions,
    threshold,
):

    y, p = synthetic_predictions

    with pytest.raises(ValueError):

        evaluate_probabilities(
            y,
            p,
            threshold=threshold,
        )


def test_threshold_boundary():

    result = evaluate_probabilities(
        [0, 1],
        [0.5, 0.5],
        threshold=0.5,
    )

    assert result["true_positives"] == 1

    assert result["false_positives"] == 1


def test_calibration_coverage(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    table = create_calibration_table(
        y, p, n_bins=5
    )

    assert table["customers"].sum() == len(y)

    assert table["defaults"].sum() == y.sum()

    assert table["population_share"].sum() == (
        pytest.approx(1)
    )


def test_calibration_endpoint_probabilities():

    table = create_calibration_table(
        [0, 1],
        [0.0, 1.0],
        n_bins=10,
    )

    assert table["bin"].tolist() == [1, 10]

    assert table["customers"].sum() == 2


@pytest.mark.parametrize(
    "n_bins",
    [0, 1, -1, 2.5, True],
)
def test_invalid_calibration_bins(n_bins):

    with pytest.raises(ValueError):

        create_calibration_table(
            [0, 1],
            [0.2, 0.8],
            n_bins=n_bins,
        )


def test_expected_calibration_error():

    result = calculate_expected_calibration_error(
        [0, 0, 0, 1],
        [0.5, 0.5, 0.5, 0.5],
    )

    assert result == pytest.approx(0.25)


def test_threshold_monotonicity(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    results = compare_thresholds(
        y, p,
        thresholds=[0.1, 0.3, 0.5, 0.7, 0.9],
    )

    assert results["recall"].is_monotonic_decreasing

    assert results["specificity"].is_monotonic_increasing

    assert results["predicted_positive_rate"].is_monotonic_decreasing


def test_threshold_invariant_metrics(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    results = compare_thresholds(
        y, p,
        thresholds=[0.2, 0.5, 0.8],
    )

    for metric in [
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
    ]:

        assert results[metric].nunique() == 1


def test_empty_threshold_grid(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    with pytest.raises(ValueError):

        compare_thresholds(y, p, thresholds=[])


def test_fold_metric_aggregation(
    synthetic_predictions,
):

    y, p = synthetic_predictions

    results = pd.DataFrame([
        evaluate_probabilities(y, p),
        evaluate_probabilities(y, y),
    ])

    summary = summarise_fold_metrics(results)

    auc = summary.loc[
        summary["metric"].eq("roc_auc")
    ].iloc[0]

    assert auc["mean"] == pytest.approx(
        (0.8125 + 1) / 2
    )

    assert auc["std"] == pytest.approx(
        np.std([0.8125, 1], ddof=1)
    )


def test_insufficient_fold_results():

    with pytest.raises(ValueError):

        summarise_fold_metrics(pd.DataFrame([{}]))


# --------------------------------------------------
# Dummy classifier
# --------------------------------------------------


def test_dummy_cross_validation(
    modelling_data,
    frozen_folds,
):

    X, y, _, audit = modelling_data

    results, probabilities, assignments = (
        run_dummy_baseline(
            X, y, frozen_folds
        )
    )

    pooled = evaluate_probabilities(
        y, probabilities
    )

    verify_dummy_results(
        results, pooled
    )

    predictions = create_oof_predictions(
        y,
        audit,
        probabilities,
        assignments,
    )

    assert len(predictions) == 24000

    assert predictions[ID_COLUMN].is_unique

    assert predictions["predicted_class"].sum() == 0


def test_dummy_invalid_fold_count(
    modelling_data,
):

    X, y, _, _ = modelling_data

    with pytest.raises(ValueError):

        run_dummy_baseline(X, y, [])


# --------------------------------------------------
# Logistic model configuration
# --------------------------------------------------


@pytest.mark.parametrize(
    "specification",
    ["raw", "reduced", "expanded"],
)
@pytest.mark.parametrize(
    "weighting",
    [None, "balanced"],
)
def test_logistic_model_configuration(
    specification,
    weighting,
):

    pipeline = build_logistic_model(
        specification=specification,
        C=1.0,
        class_weight=weighting,
    )

    model = pipeline.named_steps["model"]

    assert model.C == 1.0

    assert model.solver == "lbfgs"

    assert model.class_weight == weighting

    assert (
        pipeline.named_steps["features"].specification
        == specification
    )

    copied = clone(pipeline)

    assert copied is not pipeline


@pytest.mark.parametrize(
    "C",
    [0, -1, np.nan, np.inf],
)
def test_invalid_regularisation(C):

    with pytest.raises(ValueError):

        build_logistic_model(C=C)


def test_coefficient_summary():

    coefficients = pd.DataFrame({
        "fold": [1, 2, 1, 2],
        "feature": ["a", "a", "b", "b"],
        "coefficient": [1.0, 2.0, -1.0, 1.0],
        "absolute_coefficient": [1.0, 2.0, 1.0, 1.0],
    })

    summary = summarise_coefficients(
        coefficients
    ).set_index("feature")

    assert summary.loc["a", "mean_coefficient"] == (
        pytest.approx(1.5)
    )

    assert bool(summary.loc["a", "sign_consistent"])

    assert not bool(summary.loc["b", "sign_consistent"])


# --------------------------------------------------
# Saved baseline results
# --------------------------------------------------


def test_raw_baseline_reconciliation(
    modelling_data,
    frozen_folds,
):

    _, y, _, audit = modelling_data

    results, predictions = load_raw_baseline(
        y, audit, frozen_folds
    )

    assert len(results) == 5

    assert len(predictions) == 24000

    assert results["roc_auc"].mean() == (
        pytest.approx(0.772520, abs=1e-6)
    )


@pytest.mark.parametrize(
    "specification",
    ["raw", "reduced", "expanded"],
)
def test_unweighted_result_reconciliation(
    modelling_data,
    frozen_folds,
    specification,
):

    _, y, _, audit = modelling_data

    results, predictions = load_unweighted_results(
        specification,
        y,
        audit,
        frozen_folds,
    )

    assert len(results) == 5

    assert len(predictions) == 24000

    assert results["class_weight"].eq("none").all()


def test_balanced_training_weights(
    modelling_data,
    frozen_folds,
):

    _, y, _, _ = modelling_data

    weights = calculate_fold_class_weights(
        y, frozen_folds
    )

    assert len(weights) == 5

    weighted_non_defaults = (
        weights["training_non_defaults"]
        * weights["weight_non_default"]
    )

    weighted_defaults = (
        weights["training_defaults"]
        * weights["weight_default"]
    )

    np.testing.assert_allclose(
        weighted_non_defaults,
        weighted_defaults,
    )

    np.testing.assert_allclose(
        weighted_defaults,
        weights["training_records"] / 2,
    )


def test_feature_specification_ranking():

    comparison = pd.read_csv(
        TABLE_DIR / "feature_specification_comparison.csv"
    )

    ranked = rank_specifications(
        comparison.drop(columns=["rank"])
    )

    assert len(ranked) == 3

    assert ranked["mean_roc_auc"].is_monotonic_decreasing


def test_paired_feature_comparison():

    results = pd.read_csv(
        TABLE_DIR / "feature_specification_fold_metrics.csv"
    )

    paired = create_paired_comparison(results)

    assert len(paired) == 24

    assert (
        paired["folds_improved"]
        + paired["folds_worsened"]
        + paired["folds_tied"]
    ).eq(5).all()


def test_paired_weight_comparison():

    results = pd.read_csv(
        TABLE_DIR / "class_weight_fold_metrics.csv"
    )

    paired = create_paired_weight_comparison(
        results
    )

    assert len(paired) == 36

    assert (
        paired["folds_improved"]
        + paired["folds_worsened"]
        + paired["folds_tied"]
    ).eq(5).all()


# --------------------------------------------------
# Individual prediction audits
# --------------------------------------------------


@pytest.mark.parametrize(
    "model_name",
    list(MODEL_CONFIGURATIONS),
)
def test_individual_model_prediction_audit(
    modelling_data,
    frozen_folds,
    model_name,
):

    _, y, _, audit = modelling_data

    predictions, metrics = load_model_predictions(
        model_name,
        y,
        audit,
        frozen_folds,
    )

    assert len(predictions) == 24000

    assert len(metrics) == 5

    assert predictions[ID_COLUMN].is_unique

    assert predictions["model"].eq(model_name).all()


def test_invalid_model_identifier():

    with pytest.raises(ValueError):

        get_model_paths("invalid_model")


def test_prediction_alignment_rejects_wrong_ids(
    modelling_data,
    frozen_folds,
    long_predictions,
):

    _, y, _, audit = modelling_data

    predictions = long_predictions.loc[
        long_predictions["model"].eq("dummy_prior")
    ].copy()

    predictions.iloc[
        0,
        predictions.columns.get_loc(ID_COLUMN)
    ] = -1

    with pytest.raises(AssertionError):

        verify_prediction_alignment(
            predictions,
            y,
            audit,
            frozen_folds,
        )


# --------------------------------------------------
# Consolidated predictions
# --------------------------------------------------


def test_long_prediction_dimensions(
    long_predictions,
):

    assert long_predictions.shape == (168000, 7)

    assert long_predictions[ID_COLUMN].nunique() == 24000

    assert long_predictions["model"].nunique() == 7


def test_unique_customer_model_pairs(
    long_predictions,
):

    assert not long_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any()


def test_long_prediction_model_coverage(
    long_predictions,
):

    counts = long_predictions.groupby(
        "model"
    ).size()

    assert counts.eq(24000).all()


def test_probability_bounds(
    long_predictions,
):

    p = long_predictions[
        "predicted_probability"
    ].to_numpy()

    assert np.isfinite(p).all()

    assert ((p >= 0) & (p <= 1)).all()


def test_prediction_class_consistency(
    long_predictions,
):

    expected = (
        long_predictions["predicted_probability"] >= 0.5
    ).astype(int)

    np.testing.assert_array_equal(
        long_predictions["predicted_class"],
        expected,
    )


def test_long_prediction_reconstruction(
    long_predictions,
):

    frames = [
        long_predictions.loc[
            long_predictions["model"].eq(model)
        ]
        for model in MODEL_CONFIGURATIONS
    ]

    reconstructed = create_long_predictions(
        frames,
        expected_rows=24000,
    )

    pd.testing.assert_frame_equal(
        reconstructed.reset_index(drop=True),
        long_predictions.reset_index(drop=True),
    )


def test_wide_prediction_dimensions(
    wide_predictions,
):

    assert wide_predictions.shape == (24000, 11)

    assert wide_predictions[ID_COLUMN].is_unique

    assert wide_predictions[TARGET].sum() == 5308

    assert not wide_predictions.isna().any().any()


def test_wide_prediction_reconstruction(
    long_predictions,
    wide_predictions,
):

    reconstructed = create_wide_predictions(
        long_predictions
    )

    pd.testing.assert_frame_equal(
        reconstructed,
        wide_predictions,
        check_dtype=False,
        rtol=1e-9,
        atol=1e-12,
    )


def test_model_fold_count(fold_metrics):

    assert len(fold_metrics) == 35

    assert not fold_metrics.duplicated(
        ["model", "fold"]
    ).any()


def test_leaderboard_reconstruction(
    long_predictions,
    fold_metrics,
    leaderboard,
):

    reconstructed = create_model_leaderboard(
        long_predictions,
        fold_metrics,
    )

    pd.testing.assert_frame_equal(
        reconstructed,
        leaderboard,
        check_dtype=False,
        rtol=1e-6,
        atol=1e-8,
    )


def test_leaderboard_ranking(leaderboard):

    assert len(leaderboard) == 7

    assert leaderboard["mean_roc_auc"].is_monotonic_decreasing

    assert leaderboard["rank"].tolist() == list(
        range(1, 8)
    )


def test_logistic_discrimination_above_dummy(
    leaderboard,
):

    dummy = leaderboard.loc[
        leaderboard["model"].eq("dummy_prior")
    ].iloc[0]

    logistic = leaderboard.loc[
        leaderboard["family"].eq("logistic")
    ]

    assert logistic["mean_roc_auc"].gt(
        dummy["mean_roc_auc"]
    ).all()


def test_brier_skill_score_formula(leaderboard):

    dummy = leaderboard.loc[
        leaderboard["model"].eq("dummy_prior")
    ].iloc[0]

    expected = (
        1
        - leaderboard["pooled_brier_score"]
        / dummy["pooled_brier_score"]
    )

    np.testing.assert_allclose(
        leaderboard["pooled_brier_skill_score"],
        expected,
        atol=1e-9,
    )


def test_observed_weighting_tradeoff(leaderboard):

    logistic = leaderboard.loc[
        leaderboard["family"].eq("logistic")
    ]

    unweighted = logistic.loc[
        logistic["class_weight"].eq("none")
    ].set_index("specification")

    balanced = logistic.loc[
        logistic["class_weight"].eq("balanced")
    ].set_index("specification")

    balanced = balanced.loc[unweighted.index]

    assert (
        balanced["mean_recall"]
        > unweighted["mean_recall"]
    ).all()

    assert (
        balanced["pooled_brier_score"]
        > unweighted["pooled_brier_score"]
    ).all()


def test_prediction_correlation_matrix(
    wide_predictions,
):

    matrix = create_prediction_correlations(
        wide_predictions
    )

    assert matrix.shape == (7, 7)

    np.testing.assert_allclose(
        matrix.to_numpy(),
        matrix.to_numpy().T,
    )

    np.testing.assert_allclose(
        np.diag(matrix),
        np.ones(7),
    )


def test_threshold_comparison_count():

    thresholds = pd.read_csv(
        TABLE_DIR / "baseline_threshold_comparison.csv"
    )

    assert len(thresholds) == 133

    assert thresholds.groupby("model").size().eq(19).all()


def test_calibration_customer_coverage():

    calibration = pd.read_csv(
        TABLE_DIR / "baseline_calibration_comparison.csv"
    )

    counts = calibration.groupby(
        "model"
    )["customers"].sum()

    assert len(counts) == 7

    assert counts.eq(24000).all()


# --------------------------------------------------
# Integrity and visualisation outputs
# --------------------------------------------------


def test_baseline_prediction_integrity():

    verify_prediction_integrity()


def test_prediction_source_checksums():

    metadata = json.loads(
        (
            TABLE_DIR
            / "baseline_prediction_metadata.json"
        ).read_text(encoding="utf-8")
    )

    assert metadata["protected_test_records_used"] == 0

    assert len(metadata["sources"]) == 7

    for model_name, details in metadata["sources"].items():

        prediction_path, fold_path = get_model_paths(
            model_name
        )

        prediction_hash = hashlib.sha256(
            prediction_path.read_bytes()
        ).hexdigest()

        fold_hash = hashlib.sha256(
            fold_path.read_bytes()
        ).hexdigest()

        assert prediction_hash == details[
            "prediction_sha256"
        ]

        assert fold_hash == details[
            "fold_metrics_sha256"
        ]


@pytest.mark.parametrize(
    "filename",
    FIGURE_FILES,
)
def test_baseline_figure_files(filename):

    path = FIGURE_DIR / filename

    assert path.is_file()

    assert path.stat().st_size > 0

    with path.open("rb") as file:

        assert file.read(8) == b"\x89PNG\r\n\x1a\n"


def test_figure_inventory():

    inventory = pd.read_csv(
        TABLE_DIR / "baseline_figure_inventory.csv"
    )

    assert len(inventory) == 10

    assert set(inventory["figure"]) == set(FIGURE_FILES)

    assert inventory["resolution_dpi"].eq(300).all()

    for row in inventory.itertuples():

        path = FIGURE_DIR / row.figure

        assert path.stat().st_size == row.size_bytes

        assert hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == row.sha256


def test_baseline_documentation():

    path = (
        PROJECT_ROOT
        / "docs/baseline_modelling.md"
    )

    assert path.is_file()

    content = path.read_text(encoding="utf-8")

    for filename in FIGURE_FILES:

        assert (
            f"../outputs/figures/{filename}"
            in content
        )
