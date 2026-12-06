
"""Automated tests for machine learning and optimisation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.feature_config import (
    RAW_FEATURES,
    ID_COLUMN,
    TARGET,
    RANDOM_STATE,
)

from src.cross_validation import (
    load_modelling_data,
    load_frozen_cv_folds,
)

from src.model_training import (
    create_estimator,
    calculate_positive_class_weight,
    validate_training_inputs,
    extract_positive_probabilities,
    create_prediction_frame,
    run_model_cv,
    summarise_model_result,
)

from src.baseline_xgboost import (
    make_json_safe,
)

from src.tune_logistic import (
    create_search_grid as logistic_grid,
    rank_search_results,
    verify_ml_baseline_integrity,
)

from src.tune_random_forest import (
    create_search_grid as forest_grid,
    resolve_parameters as forest_parameters,
)

from src.tune_xgboost import (
    create_search_grid as xgboost_grid,
    resolve_parameters as xgboost_parameters,
    balanced_fold_parameters,
    verify_previous_tuning,
)

from src.compare_optimised_models import (
    create_pareto_frontier,
    create_candidate_roles,
    create_shortlist,
    audit_model,
)

from src.compare_ml_baselines import (
    evaluate_at_target_recall,
)

from src.evaluation import (
    evaluate_probabilities,
)

from src.visualise_optimised_models import (
    FIGURE_FILES,
    verify_comparison_integrity,
    load_visualisation_data,
    create_figure_inventory,
)

from src.consolidate_predictions import (
    calculate_sha256,
)


ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = ROOT / "outputs/tables"

FIGURE_DIR = ROOT / "outputs/figures"

PREDICTION_DIR = (
    ROOT / "data/processed/predictions"
)

EXPECTED_COUNTS = {
    "logistic": 30,
    "random_forest": 36,
    "xgboost": 48,
}

EXPECTED_LEADER = (
    "xgboost_expanded_unweighted_slow_learning"
)


# --------------------------------------------------
# Shared fixtures
# --------------------------------------------------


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
        TABLE_DIR / "optimised_model_leaderboard.csv"
    )


@pytest.fixture(scope="module")
def unique_leaderboard():

    return pd.read_csv(
        TABLE_DIR / "unique_model_leaderboard.csv"
    )


@pytest.fixture(scope="module")
def shortlist():

    return pd.read_csv(
        TABLE_DIR / "model_shortlist.csv"
    )


@pytest.fixture(scope="module")
def shortlist_predictions():

    return pd.read_csv(
        PREDICTION_DIR / "shortlist_predictions_long.csv",
        dtype={"profile_group": "uint64"},
    )


@pytest.fixture(scope="module")
def candidate_manifest():

    return json.loads(
        (
            TABLE_DIR
            / "provisional_candidate_manifest.json"
        ).read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def visualisation_data():

    return load_visualisation_data()


# --------------------------------------------------
# Estimator construction
# --------------------------------------------------


@pytest.mark.parametrize(
    "family,expected_type",
    [
        ("logistic", LogisticRegression),
        ("random_forest", RandomForestClassifier),
        ("xgboost", XGBClassifier),
    ],
)
def test_estimator_factory(family, expected_type):

    estimator = create_estimator(family)

    assert isinstance(estimator, expected_type)

    assert estimator.get_params()["random_state"] == (
        RANDOM_STATE
    )


def test_invalid_estimator_family():

    with pytest.raises(ValueError):

        create_estimator("unsupported")


def test_estimator_parameter_override():

    estimator = create_estimator(
        "random_forest",
        {
            "n_estimators": 7,
            "max_depth": 2,
            "n_jobs": 1,
        },
    )

    assert estimator.n_estimators == 7

    assert estimator.max_depth == 2

    assert estimator.n_jobs == 1


def test_logistic_parameter_override():

    estimator = create_estimator(
        "logistic",
        {"C": 0.1},
    )

    assert estimator.C == 0.1


def test_xgboost_parameter_override():

    estimator = create_estimator(
        "xgboost",
        {
            "max_depth": 2,
            "learning_rate": 0.02,
        },
    )

    assert estimator.max_depth == 2

    assert estimator.learning_rate == 0.02


# --------------------------------------------------
# Training-only class weighting
# --------------------------------------------------


def test_positive_class_weight():

    y = pd.Series([0, 0, 0, 1])

    assert calculate_positive_class_weight(y) == 3.0


@pytest.mark.parametrize(
    "values",
    [
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 2],
        [],
    ],
)
def test_invalid_class_weight_outcomes(values):

    with pytest.raises(ValueError):

        calculate_positive_class_weight(
            pd.Series(values, dtype=int)
        )


def test_balanced_fold_parameter_factory():

    parameters = balanced_fold_parameters(
        pd.Series([0, 0, 0, 1])
    )

    assert parameters == {
        "scale_pos_weight": 3.0
    }


def test_actual_fold_weight_ratios(
    modelling_data,
    frozen_folds,
):

    _, y, _, _ = modelling_data

    ratios = [
        calculate_positive_class_weight(
            y.iloc[train_idx]
        )
        for train_idx, _ in frozen_folds
    ]

    np.testing.assert_allclose(
        ratios,
        [
            3.522026,
            3.525472,
            3.520122,
            3.519887,
            3.519887,
        ],
        atol=1e-6,
        rtol=0,
    )


# --------------------------------------------------
# Training input validation
# --------------------------------------------------


def test_valid_training_inputs(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    validate_training_inputs(
        X, y, groups, audit, frozen_folds
    )


def test_invalid_predictor_order(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    with pytest.raises(ValueError):

        validate_training_inputs(
            X[RAW_FEATURES[::-1]],
            y,
            groups,
            audit,
            frozen_folds,
        )


def test_unequal_training_lengths(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    with pytest.raises(ValueError):

        validate_training_inputs(
            X,
            y.iloc[:-1],
            groups,
            audit,
            frozen_folds,
        )


def test_misaligned_training_indices(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    shifted = y.copy()

    shifted.index = shifted.index + 1

    with pytest.raises(ValueError):

        validate_training_inputs(
            X,
            shifted,
            groups,
            audit,
            frozen_folds,
        )


def test_single_class_training_outcomes(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    invalid_y = y.copy()

    invalid_y[:] = 0

    with pytest.raises(ValueError):

        validate_training_inputs(
            X,
            invalid_y,
            groups,
            audit,
            frozen_folds,
        )


def test_duplicate_customer_identifiers(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    invalid_audit = audit.copy()

    invalid_audit.loc[
        invalid_audit.index[1],
        ID_COLUMN,
    ] = invalid_audit.iloc[0][ID_COLUMN]

    with pytest.raises(ValueError):

        validate_training_inputs(
            X,
            y,
            groups,
            invalid_audit,
            frozen_folds,
        )


def test_invalid_fold_count(
    modelling_data,
    frozen_folds,
):

    X, y, groups, audit = modelling_data

    with pytest.raises(ValueError):

        validate_training_inputs(
            X,
            y,
            groups,
            audit,
            frozen_folds[:-1],
        )


# --------------------------------------------------
# Probability extraction
# --------------------------------------------------


class DummyProbabilityEstimator:

    def __init__(self, classes):

        self.classes_ = np.asarray(classes)


class DummyProbabilityPipeline:

    def __init__(self, classes, probabilities):

        self.named_steps = {
            "model": DummyProbabilityEstimator(classes)
        }

        self.probabilities = np.asarray(
            probabilities,
            dtype=float,
        )

    def predict_proba(self, X):

        return self.probabilities


def test_extract_positive_class_probabilities():

    pipeline = DummyProbabilityPipeline(
        [0, 1],
        [
            [0.8, 0.2],
            [0.3, 0.7],
        ],
    )

    X = pd.DataFrame({"x": [1, 2]})

    actual = extract_positive_probabilities(
        pipeline, X
    )

    np.testing.assert_allclose(
        actual, [0.2, 0.7]
    )


def test_extract_reversed_class_order():

    pipeline = DummyProbabilityPipeline(
        [1, 0],
        [
            [0.2, 0.8],
            [0.7, 0.3],
        ],
    )

    X = pd.DataFrame({"x": [1, 2]})

    actual = extract_positive_probabilities(
        pipeline, X
    )

    np.testing.assert_allclose(
        actual, [0.2, 0.7]
    )


@pytest.mark.parametrize(
    "classes,probabilities",
    [
        ([0, 2], [[0.8, 0.2], [0.3, 0.7]]),
        ([0, 1], [[0.8], [0.3]]),
        ([0, 1], [[np.nan, 0.2], [0.3, 0.7]]),
        ([0, 1], [[1.2, -0.2], [0.3, 0.7]]),
    ],
)
def test_invalid_probability_outputs(
    classes,
    probabilities,
):

    pipeline = DummyProbabilityPipeline(
        classes, probabilities
    )

    X = pd.DataFrame({"x": [1, 2]})

    with pytest.raises(ValueError):

        extract_positive_probabilities(
            pipeline, X
        )


def test_probability_rows_must_sum_to_one():

    pipeline = DummyProbabilityPipeline(
        [0, 1],
        [
            [0.8, 0.8],
            [0.3, 0.7],
        ],
    )

    X = pd.DataFrame({"x": [1, 2]})

    with pytest.raises(AssertionError):

        extract_positive_probabilities(
            pipeline, X
        )


# --------------------------------------------------
# Prediction frame creation
# --------------------------------------------------


def test_prediction_frame_threshold_boundary():

    y = pd.Series([0, 1, 1])

    audit = pd.DataFrame({
        ID_COLUMN: [1, 2, 3],
        "profile_group": [10, 20, 30],
    })

    frame = create_prediction_frame(
        "example",
        y,
        audit,
        np.array([0.49, 0.50, 0.80]),
        np.array([1, 2, 3]),
    )

    assert frame["predicted_class"].tolist() == [
        0, 1, 1
    ]

    assert frame["model"].eq("example").all()

    assert frame[ID_COLUMN].is_unique


def test_prediction_frame_rejects_missing_values():

    y = pd.Series([0, 1])

    audit = pd.DataFrame({
        ID_COLUMN: [1, 2],
        "profile_group": [10, 20],
    })

    with pytest.raises(ValueError):

        create_prediction_frame(
            "example",
            y,
            audit,
            np.array([np.nan, 0.8]),
            np.array([1, 2]),
        )


# --------------------------------------------------
# Direct cross-validation training tests
# --------------------------------------------------


@pytest.fixture(
    scope="module",
    params=[
        (
            "logistic",
            {"C": 0.1},
        ),
        (
            "random_forest",
            {
                "n_estimators": 3,
                "max_depth": 2,
                "n_jobs": 1,
            },
        ),
        (
            "xgboost",
            {
                "n_estimators": 3,
                "max_depth": 2,
                "n_jobs": 1,
            },
        ),
    ],
)
def smoke_result(
    request,
    modelling_data,
    frozen_folds,
):

    family, parameters = request.param

    X, y, groups, audit = modelling_data

    return run_model_cv(
        X=X,
        y=y,
        groups=groups,
        audit=audit,
        folds=frozen_folds,
        model_family=family,
        specification="reduced",
        model_name=f"test_{family}",
        parameters=parameters,
        fold_parameter_factory=(
            balanced_fold_parameters
            if family == "xgboost"
            else None
        ),
        verbose=False,
    )


def test_direct_training_fold_coverage(smoke_result):

    assert len(smoke_result.fold_metrics) == 5

    assert len(smoke_result.oof_predictions) == 24000

    assert smoke_result.oof_predictions[
        ID_COLUMN
    ].is_unique


def test_direct_training_probability_bounds(smoke_result):

    probabilities = smoke_result.oof_predictions[
        "predicted_probability"
    ]

    assert probabilities.between(0, 1).all()

    assert np.isfinite(probabilities).all()


def test_direct_training_metrics(smoke_result):

    predictions = smoke_result.oof_predictions

    metrics = evaluate_probabilities(
        predictions[TARGET],
        predictions["predicted_probability"],
    )

    assert metrics["defaults"] == 5308

    assert metrics["roc_auc"] == pytest.approx(
        smoke_result.pooled_metrics["roc_auc"]
    )

    assert metrics["brier_score"] == pytest.approx(
        smoke_result.pooled_metrics["brier_score"]
    )


def test_direct_training_diagnostics(smoke_result):

    frame = smoke_result.fold_metrics

    family = smoke_result.model_family

    if family == "logistic":

        assert frame["iterations"].gt(0).all()

    elif family == "random_forest":

        assert frame["fitted_trees"].eq(3).all()

        assert frame["mean_tree_depth"].le(2).all()

    else:

        assert frame["boosting_rounds"].eq(3).all()

        weights = [
            row["parameters"]["scale_pos_weight"]
            for row in smoke_result.configuration[
                "effective_fold_parameters"
            ]
        ]

        assert all(weight > 1 for weight in weights)


def test_direct_training_generalisation_gap(smoke_result):

    frame = smoke_result.fold_metrics

    np.testing.assert_allclose(
        frame["roc_auc_generalisation_gap"],
        frame["training_roc_auc"] - frame["roc_auc"],
    )


def test_direct_training_summary(smoke_result):

    summary = summarise_model_result(
        smoke_result
    )

    assert summary["records"] == 24000

    assert summary["folds"] == 5

    assert summary["input_features"] == 16

    assert summary["mean_roc_auc"] == pytest.approx(
        smoke_result.fold_metrics["roc_auc"].mean()
    )


def test_direct_training_calibration_coverage(smoke_result):

    assert smoke_result.calibration[
        "customers"
    ].sum() == 24000


# --------------------------------------------------
# Hyperparameter search grids
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory,expected",
    [
        (logistic_grid, 30),
        (forest_grid, 36),
        (xgboost_grid, 48),
    ],
)
def test_search_grid_size(factory, expected):

    grid = factory()

    assert len(grid) == expected

    names = [item["model"] for item in grid]

    assert len(set(names)) == expected


def test_logistic_search_space():

    grid = logistic_grid()

    assert {item["C"] for item in grid} == {
        0.001, 0.01, 0.1, 1.0, 10.0
    }

    assert {
        item["class_weight"]
        for item in grid
    } == {None, "balanced"}


def test_forest_search_space():

    grid = forest_grid()

    assert {
        item["max_depth"] for item in grid
    } == {4, 8, 12}

    assert {
        item["min_samples_leaf"]
        for item in grid
    } == {5, 20}


def test_forest_parameter_resolution():

    for configuration in forest_grid():

        parameters = forest_parameters(
            configuration
        )

        assert parameters["n_estimators"] == 300

        assert parameters["max_depth"] == (
            configuration["max_depth"]
        )

        assert parameters["min_samples_leaf"] == (
            configuration["min_samples_leaf"]
        )


def test_xgboost_search_profiles():

    grid = xgboost_grid()

    assert len({
        item["profile"] for item in grid
    }) == 8


def test_xgboost_parameter_resolution():

    for configuration in xgboost_grid():

        parameters = xgboost_parameters(
            configuration
        )

        assert parameters["scale_pos_weight"] == 1.0

        assert parameters["max_depth"] in {
            2, 3, 4, 5
        }

        assert parameters["n_estimators"] in {
            300, 400, 500
        }


def test_total_boosting_rounds():

    rounds = sum(
        xgboost_parameters(item)["n_estimators"] * 5
        for item in xgboost_grid()
    )

    assert rounds == 81000


# --------------------------------------------------
# JSON metadata safety
# --------------------------------------------------


def test_json_safe_nonfinite_values():

    original = {
        "missing": np.nan,
        "positive": np.inf,
        "negative": -np.inf,
        "nested": [
            np.int64(3),
            np.float64(0.5),
        ],
    }

    converted = make_json_safe(original)

    serialised = json.dumps(
        converted,
        allow_nan=False,
    )

    restored = json.loads(serialised)

    assert restored["missing"] == "NaN"

    assert restored["positive"] == "Infinity"

    assert restored["negative"] == "-Infinity"

    assert restored["nested"] == [3, 0.5]


# --------------------------------------------------
# Search ranking
# --------------------------------------------------


def test_search_ranking_hierarchy():

    frame = pd.DataFrame({
        "model": ["d", "c", "b", "a"],
        "mean_roc_auc": [0.8, 0.8, 0.8, 0.7],
        "mean_average_precision": [
            0.5, 0.6, 0.6, 0.9
        ],
        "input_features": [16, 37, 16, 16],
    })

    ranked = rank_search_results(frame)

    assert ranked["model"].tolist() == [
        "b", "c", "d", "a"
    ]

    assert ranked["rank"].tolist() == [
        1, 2, 3, 4
    ]


# --------------------------------------------------
# Experiment integrity
# --------------------------------------------------


def test_baseline_integrity():

    verify_ml_baseline_integrity()


@pytest.mark.parametrize(
    "family,expected",
    list(EXPECTED_COUNTS.items()),
)
def test_tuning_output_integrity(family, expected):

    results = verify_previous_tuning(family)

    assert len(results) == expected

    assert results["model"].is_unique


@pytest.mark.parametrize(
    "family,expected",
    list(EXPECTED_COUNTS.items()),
)
def test_tuning_fold_counts(family, expected):

    frame = pd.read_csv(
        TABLE_DIR
        / f"{family}_tuning_fold_metrics.csv"
    )

    assert len(frame) == expected * 5

    assert not frame.duplicated(
        ["model", "fold"]
    ).any()

    assert frame.groupby("model").size().eq(5).all()


@pytest.mark.parametrize(
    "family,expected",
    list(EXPECTED_COUNTS.items()),
)
def test_tuning_prediction_coverage(family, expected):

    frame = pd.read_csv(
        PREDICTION_DIR
        / f"{family}_tuning_predictions.csv",
        dtype={"profile_group": "uint64"},
    )

    assert frame.shape == (
        expected * 24000, 7
    )

    assert not frame.isna().any().any()

    assert not frame.duplicated(
        [ID_COLUMN, "model"]
    ).any()

    assert frame.groupby(
        "model"
    ).size().eq(24000).all()

    assert frame["predicted_probability"].between(
        0, 1
    ).all()


@pytest.mark.parametrize(
    "family,expected",
    [
        ("logistic", 6),
        ("xgboost", 3),
    ],
)
def test_reproduced_reference_counts(family, expected):

    frame = pd.read_csv(
        TABLE_DIR / f"{family}_tuning_results.csv"
    )

    assert frame["reference_reproduced"].sum() == (
        expected
    )


def test_forest_complexity_restrictions():

    frame = pd.read_csv(
        TABLE_DIR
        / "random_forest_tuning_fold_metrics.csv"
    )

    assert frame["fitted_trees"].eq(300).all()

    assert (
        frame["mean_tree_depth"]
        <= frame["max_depth"] + 1e-10
    ).all()

    assert (
        frame["mean_tree_leaves"]
        <= 2 ** frame["max_depth"] + 1e-10
    ).all()


def test_xgboost_weighting_records():

    frame = pd.read_csv(
        TABLE_DIR / "xgboost_weighting_comparison.csv"
    )

    assert len(frame) == 24

    assert (
        frame["difference_mean_roc_auc"] < 0
    ).sum() == 22

    assert (
        frame["difference_pooled_brier_score"] > 0
    ).all()

    assert (
        frame["difference_mean_recall"] > 0
    ).all()

    assert (
        frame["difference_mean_specificity"] < 0
    ).all()


# --------------------------------------------------
# Consolidated leaderboard
# --------------------------------------------------


def test_complete_leaderboard(leaderboard):

    assert len(leaderboard) == 127

    assert leaderboard["model"].is_unique

    assert leaderboard[
        "overall_rank"
    ].tolist() == list(range(1, 128))


def test_distinct_leaderboard(unique_leaderboard):

    assert len(unique_leaderboard) == 118

    assert unique_leaderboard["model"].is_unique

    assert unique_leaderboard[
        "unique_rank"
    ].tolist() == list(range(1, 119))


def test_reproduced_entries_removed(
    leaderboard,
    unique_leaderboard,
):

    reproduced = leaderboard.loc[
        leaderboard["is_reproduced_reference"]
    ]

    assert len(reproduced) == 9

    references = set(
        reproduced["reference_model"]
    )

    assert not references.intersection(
        unique_leaderboard["model"]
    )


def test_leaderboard_order(unique_leaderboard):

    assert unique_leaderboard[
        "mean_roc_auc"
    ].is_monotonic_decreasing


def test_verified_discrimination_leader(
    unique_leaderboard,
):

    leader = unique_leaderboard.iloc[0]

    assert leader["model"] == EXPECTED_LEADER

    assert leader["mean_roc_auc"] == pytest.approx(
        0.785195,
        abs=1e-6,
    )

    assert leader[
        "mean_average_precision"
    ] == pytest.approx(
        0.565610,
        abs=1e-6,
    )

    assert leader[
        "pooled_brier_score"
    ] == pytest.approx(
        0.133314,
        abs=1e-6,
    )


def test_audit_summary():

    frame = pd.read_csv(
        TABLE_DIR / "optimisation_audit.csv"
    )

    assert len(frame) == 127

    assert frame["customers"].sum() == 3048000

    assert frame["folds"].sum() == 635

    assert frame["validation_coverage"].eq(1.0).all()

    assert frame["metric_reconciliation"].eq(
        "passed"
    ).all()

    assert frame["prediction_alignment"].eq(
        "passed"
    ).all()


# --------------------------------------------------
# Pareto frontier
# --------------------------------------------------


def test_synthetic_pareto_frontier():

    frame = pd.DataFrame({
        "model": ["a", "b", "c"],
        "family": ["xgboost"] * 3,
        "class_weight": ["none"] * 3,
        "mean_roc_auc": [0.8, 0.7, 0.79],
        "mean_average_precision": [
            0.6, 0.5, 0.59
        ],
        "pooled_brier_score": [
            0.13, 0.14, 0.131
        ],
        "input_features": [37, 37, 16],
    })

    frontier = create_pareto_frontier(frame)

    assert set(frontier["model"]) == {"a", "c"}


def test_actual_pareto_frontier(unique_leaderboard):

    frontier = create_pareto_frontier(
        unique_leaderboard
    )

    assert len(frontier) == 2

    assert set(frontier["model"]) == {
        EXPECTED_LEADER,
        "xgboost_reduced_unweighted_conservative",
    }


def test_candidate_roles(unique_leaderboard):

    roles = create_candidate_roles(
        unique_leaderboard
    )

    assert len(roles) == 12

    assert roles["model"].nunique() == 10

    assert roles.groupby(
        "family"
    ).size().eq(4).all()


def test_shortlist_reconstruction(
    unique_leaderboard,
    shortlist,
):

    roles = create_candidate_roles(
        unique_leaderboard
    )

    reconstructed = create_shortlist(
        unique_leaderboard,
        roles,
    )

    assert reconstructed["model"].tolist() == (
        shortlist["model"].tolist()
    )


# --------------------------------------------------
# Shortlist prediction audit
# --------------------------------------------------


def test_shortlist_dimensions(
    shortlist,
    shortlist_predictions,
):

    assert len(shortlist) == 10

    assert shortlist_predictions.shape == (
        240000, 7
    )


def test_shortlist_prediction_completeness(
    shortlist_predictions,
):

    assert not shortlist_predictions.isna().any().any()

    assert not shortlist_predictions.duplicated(
        [ID_COLUMN, "model"]
    ).any()

    assert shortlist_predictions.groupby(
        ID_COLUMN
    )["model"].nunique().eq(10).all()


def test_shortlist_probability_metrics(
    shortlist,
    shortlist_predictions,
):

    for row in shortlist.to_dict("records"):

        subset = shortlist_predictions.loc[
            shortlist_predictions["model"].eq(
                row["model"]
            )
        ]

        metrics = evaluate_probabilities(
            subset[TARGET],
            subset["predicted_probability"],
        )

        for metric in [
            "roc_auc",
            "average_precision",
            "brier_score",
            "log_loss",
        ]:

            assert metrics[metric] == pytest.approx(
                row[f"pooled_{metric}"],
                rel=1e-6,
                abs=1e-8,
            )


def test_independent_leader_audit(
    shortlist,
    shortlist_predictions,
    modelling_data,
    frozen_folds,
):

    _, y, _, audit = modelling_data

    predictions = shortlist_predictions.loc[
        shortlist_predictions["model"].eq(
            EXPECTED_LEADER
        )
    ].reset_index(drop=True)

    fold_metrics = pd.read_csv(
        TABLE_DIR / "xgboost_tuning_fold_metrics.csv"
    )

    stored = fold_metrics.loc[
        fold_metrics["model"].eq(EXPECTED_LEADER)
    ]

    summary = shortlist.loc[
        shortlist["model"].eq(EXPECTED_LEADER)
    ].iloc[0].to_dict()

    result = audit_model(
        EXPECTED_LEADER,
        predictions,
        stored,
        summary,
        y,
        audit,
        frozen_folds,
    )

    assert result["metric_reconciliation"] == "passed"

    assert result["validation_coverage"] == 1.0


# --------------------------------------------------
# Matched recall analysis
# --------------------------------------------------


def test_synthetic_matched_recall():

    y = np.array([0, 0, 1, 1])

    probabilities = np.array([
        0.1, 0.2, 0.8, 0.9
    ])

    result = evaluate_at_target_recall(
        y,
        probabilities,
        target_recall=0.5,
    )

    assert result["true_positives"] == 1

    assert result["false_positives"] == 0


@pytest.mark.parametrize(
    "target",
    [0, -0.5, 1.5],
)
def test_invalid_matched_recall_target(target):

    with pytest.raises(ValueError):

        evaluate_at_target_recall(
            [0, 1],
            [0.2, 0.8],
            target_recall=target,
        )


def test_matched_recall_coverage():

    frame = pd.read_csv(
        TABLE_DIR / "shortlist_matched_recall.csv"
    )

    assert len(frame) == 30

    assert (
        frame["achieved_recall"]
        >= frame["target_recall"] - 1e-12
    ).all()

    assert frame.groupby(
        "model"
    ).size().eq(3).all()


@pytest.mark.parametrize(
    "target,expected_model,expected_fp",
    [
        (
            0.4,
            "xgboost_reduced_unweighted_conservative",
            1110,
        ),
        (
            0.6,
            "xgboost_reduced_unweighted_conservative",
            3211,
        ),
        (
            0.8,
            "logistic_expanded_unweighted_c_0p01",
            7941,
        ),
    ],
)
def test_verified_operating_point_leaders(
    target,
    expected_model,
    expected_fp,
):

    frame = pd.read_csv(
        TABLE_DIR / "shortlist_matched_recall.csv"
    )

    subset = frame.loc[
        frame["target_recall"].eq(target)
    ]

    leader = subset.loc[
        subset["false_positives"].idxmin()
    ]

    assert leader["model"] == expected_model

    assert leader["false_positives"] == expected_fp


# --------------------------------------------------
# Candidate manifest
# --------------------------------------------------


def test_candidate_manifest_status(candidate_manifest):

    assert candidate_manifest["unique_candidates"] == 10

    assert candidate_manifest[
        "final_model_selected"
    ] is False

    assert candidate_manifest[
        "final_threshold_selected"
    ] is False

    assert candidate_manifest[
        "calibration_completed"
    ] is False

    assert candidate_manifest[
        "protected_test_records_used"
    ] == 0


def test_candidate_manifest_model_coverage(
    candidate_manifest,
    shortlist,
):

    names = {
        row["model"]
        for row in candidate_manifest["candidates"]
    }

    assert names == set(shortlist["model"])


def test_leading_candidate_parameters(
    candidate_manifest,
):

    leader = next(
        item
        for item in candidate_manifest["candidates"]
        if item["model"] == EXPECTED_LEADER
    )

    parameters = leader["configuration"][
        "requested_parameters"
    ]

    assert parameters["max_depth"] == 3

    assert parameters["n_estimators"] == 500

    assert parameters["learning_rate"] == 0.02

    assert parameters["scale_pos_weight"] == 1.0


# --------------------------------------------------
# Visualisation integrity
# --------------------------------------------------


def test_comparison_integrity():

    metadata = verify_comparison_integrity()

    assert metadata[
        "prediction_records_audited"
    ] == 3048000

    assert metadata[
        "protected_test_records_used"
    ] == 0


def test_visualisation_data(visualisation_data):

    assert visualisation_data[
        "predictions"
    ].shape == (24000, 14)

    assert len(
        visualisation_data["shortlist"]
    ) == 10

    assert visualisation_data[
        "correlations"
    ].shape == (10, 10)


def test_prediction_correlation_symmetry(
    visualisation_data,
):

    matrix = visualisation_data[
        "correlations"
    ].to_numpy()

    np.testing.assert_allclose(
        matrix,
        matrix.T,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        np.diag(matrix),
        np.ones(10),
    )


@pytest.mark.parametrize("filename", FIGURE_FILES)
def test_machine_learning_png_files(filename):

    path = FIGURE_DIR / filename

    assert path.is_file()

    assert path.stat().st_size > 0

    with path.open("rb") as file:

        assert file.read(8) == (
            b"\x89PNG\r\n\x1a\n"
        )


def test_figure_inventory_reconstruction():

    stored = pd.read_csv(
        TABLE_DIR
        / "optimised_model_figure_inventory.csv"
    )

    reconstructed = create_figure_inventory()

    assert len(stored) == 12

    pd.testing.assert_frame_equal(
        stored,
        reconstructed,
        check_dtype=False,
    )


def test_visualisation_metadata():

    path = (
        TABLE_DIR
        / "optimised_model_visualisation_metadata.json"
    )

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert metadata["figures_generated"] == 12

    assert metadata["resolution_dpi"] == 300

    assert metadata["protected_test_records_used"] == 0

    assert metadata["figure_inventory_sha256"] == (
        calculate_sha256(
            TABLE_DIR
            / "optimised_model_figure_inventory.csv"
        )
    )


def test_machine_learning_documentation():

    path = ROOT / "docs/machine_learning.md"

    assert path.is_file()

    text = path.read_text(encoding="utf-8")

    for filename in FIGURE_FILES:

        assert (
            f"../outputs/figures/{filename}"
            in text
        )

    assert "0.785195" in text

    assert "0.133314" in text

    assert "118 distinct configurations" in text
