
"""Publication-quality visualisations of optimised credit risk models."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

from src.feature_config import TARGET, ID_COLUMN

from src.partition_integrity import (
    verify_partition_integrity,
)

from src.cross_validation import (
    verify_cv_integrity,
)

from src.consolidate_predictions import (
    calculate_sha256,
)

from src.tune_logistic import (
    verify_ml_baseline_integrity,
)

from src.tune_xgboost import (
    verify_previous_tuning,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)


FAMILY_COLOURS = {
    "logistic": "#35618D",
    "random_forest": "#D97757",
    "xgboost": "#429780",
    "dummy": "#999999",
}

FAMILY_LABELS = {
    "logistic": "Logistic regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "dummy": "Dummy classifier",
}

SPECIFICATION_COLOURS = {
    "raw": "#90A9C1",
    "reduced": "#429780",
    "expanded": "#35618D",
}

MODEL_LABELS = {
    "xgboost_expanded_unweighted_slow_learning":
        "XGB expanded slow (U)",

    "xgboost_reduced_unweighted_conservative":
        "XGB reduced conservative (U)",

    "random_forest_expanded_balanced_d_8_leaf_20":
        "RF expanded d8 leaf20 (B)",

    "random_forest_expanded_unweighted_d_8_leaf_5":
        "RF expanded d8 leaf5 (U)",

    "random_forest_reduced_unweighted_d_8_leaf_20":
        "RF reduced d8 leaf20 (U)",

    "random_forest_reduced_unweighted_d_12_leaf_20":
        "RF reduced d12 leaf20 (U)",

    "logistic_expanded_balanced_c_0p01":
        "LR expanded C=0.01 (B)",

    "logistic_expanded_unweighted_c_0p01":
        "LR expanded C=0.01 (U)",

    "logistic_expanded_unweighted_c_0p1":
        "LR expanded C=0.1 (U)",

    "logistic_reduced_balanced_c_0p1":
        "LR reduced C=0.1 (B)",
}


FIGURE_FILES = [
    "32_model_family_optimisation.png",
    "33_logistic_regularisation_sensitivity.png",
    "34_random_forest_complexity_sensitivity.png",
    "35_xgboost_profile_sensitivity.png",
    "36_optimised_generalisation_gaps.png",
    "37_model_pareto_frontier.png",
    "38_shortlist_roc_curves.png",
    "39_shortlist_precision_recall_curves.png",
    "40_shortlist_calibration_curves.png",
    "41_shortlist_brier_skill.png",
    "42_shortlist_matched_recall.png",
    "43_shortlist_prediction_correlations.png",
]


sns.set_theme(
    style="whitegrid",
    context="notebook",
)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.titlesize": 13,
})


# --------------------------------------------------
# Reproducibility verification
# --------------------------------------------------


def verify_comparison_integrity():
    """Verify modelling dependencies and consolidated outputs."""

    verify_partition_integrity()

    verify_cv_integrity()

    verify_ml_baseline_integrity()

    for family in [
        "logistic",
        "random_forest",
        "xgboost",
    ]:
        verify_previous_tuning(family)

    metadata_path = (
        TABLE_DIR
        / "optimised_model_comparison_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    expected = {
        "customers": 24000,
        "evaluated_experiment_entries": 127,
        "distinct_configurations": 118,
        "model_fold_results_audited": 635,
        "prediction_records_audited": 3048000,
        "unique_shortlisted_candidates": 10,
        "protected_test_records_used": 0,
    }

    for key, value in expected.items():

        if metadata[key] != value:
            raise ValueError(
                f"Unexpected metadata value: {key}"
            )

    for filename, expected_hash in (
        metadata["dependencies"].items()
    ):

        path = TABLE_DIR / filename

        if calculate_sha256(path) != expected_hash:
            raise ValueError(
                f"Dependency checksum mismatch: {path}"
            )

    for relative_path, details in (
        metadata["outputs"].items()
    ):

        path = PROJECT_ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != details["size_bytes"]:
            raise ValueError(
                f"Output size mismatch: {path}"
            )

        if calculate_sha256(path) != details["sha256"]:
            raise ValueError(
                f"Output checksum mismatch: {path}"
            )

    print("Optimised comparison integrity: PASSED")

    return metadata


# --------------------------------------------------
# Load verified analytical outputs
# --------------------------------------------------


def load_visualisation_data():

    data = {
        "leaderboard": pd.read_csv(
            TABLE_DIR / "unique_model_leaderboard.csv"
        ),
        "families": pd.read_csv(
            TABLE_DIR / "model_family_improvements.csv"
        ),
        "logistic": pd.read_csv(
            TABLE_DIR / "logistic_tuning_results.csv"
        ),
        "forest": pd.read_csv(
            TABLE_DIR / "random_forest_tuning_results.csv"
        ),
        "xgboost": pd.read_csv(
            TABLE_DIR / "xgboost_tuning_results.csv"
        ),
        "pareto": pd.read_csv(
            TABLE_DIR / "model_pareto_frontier.csv"
        ),
        "shortlist": pd.read_csv(
            TABLE_DIR / "model_shortlist.csv"
        ),
        "matched": pd.read_csv(
            TABLE_DIR / "shortlist_matched_recall.csv"
        ),
        "calibration": pd.read_csv(
            TABLE_DIR / "shortlist_calibration.csv"
        ),
        "correlations": pd.read_csv(
            TABLE_DIR
            / "shortlist_prediction_correlations.csv",
            index_col="model",
        ),
        "predictions": pd.read_csv(
            PREDICTION_DIR
            / "shortlist_predictions_wide.csv",
            dtype={"profile_group": "uint64"},
        ),
    }

    expected_counts = {
        "leaderboard": 118,
        "families": 3,
        "logistic": 30,
        "forest": 36,
        "xgboost": 48,
        "pareto": 2,
        "shortlist": 10,
        "matched": 30,
        "predictions": 24000,
    }

    for key, count in expected_counts.items():

        if len(data[key]) != count:
            raise ValueError(
                f"Unexpected dataset dimensions: {key}"
            )

    predictions = data["predictions"]

    if predictions.shape != (24000, 14):
        raise ValueError(
            "Unexpected wide prediction dimensions."
        )

    if not predictions[ID_COLUMN].is_unique:
        raise ValueError(
            "Duplicate customer identifiers."
        )

    if predictions[TARGET].sum() != 5308:
        raise ValueError(
            "Unexpected default count."
        )

    if predictions.isna().any().any():
        raise ValueError(
            "Missing prediction values."
        )

    names = data["shortlist"]["model"].tolist()

    if set(names) != set(MODEL_LABELS):
        raise ValueError(
            "Unexpected shortlisted models."
        )

    probabilities = predictions[names].to_numpy(
        dtype=float
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Invalid probability bounds.")

    if data["correlations"].shape != (10, 10):
        raise ValueError(
            "Incorrect correlation matrix dimensions."
        )

    return data


# --------------------------------------------------
# Plotting helpers
# --------------------------------------------------


def model_label(name):

    return MODEL_LABELS.get(
        name,
        name.replace("_", " "),
    )


def model_style(row):

    return {
        "color": FAMILY_COLOURS[row["family"]],
        "linestyle": (
            "--"
            if row["class_weight"] == "balanced"
            else "-"
        ),
    }


def save_figure(fig, filename):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size == 0:
        raise ValueError(
            f"Empty figure: {filename}"
        )

    print(f"Generated: {filename}")


# --------------------------------------------------
# Figure 32: model family improvements
# --------------------------------------------------


def plot_family_improvements(data):

    frame = data["families"].copy()

    labels = frame["family"].map(
        FAMILY_LABELS
    )

    positions = np.arange(len(frame))

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
    )

    metrics = [
        (
            "baseline_auc",
            "optimised_auc",
            "Mean validation ROC-AUC",
            (0.74, 0.80),
        ),
        (
            "baseline_lowest_brier",
            "optimised_lowest_brier",
            "Lowest pooled Brier score",
            (0.13, 0.142),
        ),
    ]

    for ax, settings in zip(axes, metrics):

        baseline, optimised, title, limits = settings

        for i, row in frame.iterrows():

            ax.plot(
                [row[baseline], row[optimised]],
                [i, i],
                color="#BBBBBB",
                linewidth=2,
            )

        ax.scatter(
            frame[baseline],
            positions,
            color="#90A9C1",
            s=75,
            label="Baseline",
            zorder=3,
        )

        ax.scatter(
            frame[optimised],
            positions,
            color="#35618D",
            s=75,
            label="Optimised",
            zorder=3,
        )

        ax.set_yticks(
            positions,
            labels=labels,
        )

        ax.set_xlim(limits)

        ax.set_ylim(-0.5, len(frame) - 0.5)

        ax.invert_yaxis()

        ax.set_title(title)

        ax.legend(loc="best")

        ax.xaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.3f")
        )

    fig.suptitle(
        "Predictive performance before and after optimisation",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Metric-specific family leaders; development data only.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])

    save_figure(fig, FIGURE_FILES[0])


# --------------------------------------------------
# Figure 33: logistic regularisation
# --------------------------------------------------


def plot_logistic_sensitivity(data):

    frame = data["logistic"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
    )

    for (specification, weighting), subset in (
        frame.groupby(
            ["specification", "class_weight"]
        )
    ):

        subset = subset.sort_values("C")

        label = f"{specification.title()} / {weighting}"

        style = {
            "color": SPECIFICATION_COLOURS[
                specification
            ],
            "linestyle": (
                "--"
                if weighting == "balanced"
                else "-"
            ),
            "marker": "o",
            "markersize": 4,
            "label": label,
        }

        axes[0].plot(
            subset["C"],
            subset["mean_roc_auc"],
            **style,
        )

        axes[1].plot(
            subset["C"],
            subset["pooled_brier_score"],
            **style,
        )

    for ax in axes:

        ax.set_xscale("log")

        ax.set_xlabel(
            "Regularisation parameter C"
        )

        ax.axvline(
            1.0,
            color="#999999",
            linestyle=":",
            linewidth=1.2,
        )

    axes[0].set_ylabel(
        "Mean validation ROC-AUC"
    )

    axes[0].set_title("Discrimination")

    axes[1].set_ylabel(
        "Pooled Brier score"
    )

    axes[1].set_title("Probability quality")

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        "Logistic regression regularisation sensitivity",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0.13, 1, 0.94]
    )

    save_figure(fig, FIGURE_FILES[1])


# --------------------------------------------------
# Figure 34: Random Forest complexity
# --------------------------------------------------


def plot_forest_sensitivity(data):

    frame = data["forest"].loc[
        data["forest"]["class_weight"].eq("none")
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
    )

    for (specification, leaf), subset in (
        frame.groupby(
            ["specification", "min_samples_leaf"]
        )
    ):

        subset = subset.sort_values(
            "max_depth"
        )

        style = {
            "color": SPECIFICATION_COLOURS[
                specification
            ],
            "linestyle": (
                "-"
                if leaf == 20
                else "--"
            ),
            "marker": "o",
            "markersize": 5,
            "label": (
                f"{specification.title()} / leaf {leaf}"
            ),
        }

        axes[0].plot(
            subset["max_depth"],
            subset["mean_roc_auc"],
            **style,
        )

        axes[1].plot(
            subset["max_depth"],
            subset["mean_generalisation_gap"],
            **style,
        )

    for ax in axes:

        ax.set_xticks([4, 8, 12])

        ax.set_xlabel("Maximum tree depth")

    axes[0].set_ylabel(
        "Mean validation ROC-AUC"
    )

    axes[0].set_title("Discrimination")

    axes[1].set_ylabel(
        "Training minus validation ROC-AUC"
    )

    axes[1].set_title("Generalisation gap")

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        "Random Forest complexity sensitivity — unweighted models",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0.13, 1, 0.94]
    )

    save_figure(fig, FIGURE_FILES[2])


# --------------------------------------------------
# Figure 35: XGBoost profiles
# --------------------------------------------------


def plot_xgboost_sensitivity(data):

    frame = data["xgboost"].loc[
        data["xgboost"]["class_weight"].eq("none")
    ].copy()

    profiles = [
        "reference",
        "shallow",
        "conservative",
        "moderate",
        "slow_learning",
        "regularised",
        "deeper_regularised",
        "strong_regularisation",
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 7),
    )

    metrics = [
        (
            "mean_roc_auc",
            "Mean validation ROC-AUC",
            "YlGn",
            ".4f",
        ),
        (
            "pooled_brier_score",
            "Pooled Brier score",
            "YlGn_r",
            ".4f",
        ),
    ]

    for ax, settings in zip(axes, metrics):

        metric, title, colour, formatting = settings

        matrix = frame.pivot(
            index="profile",
            columns="specification",
            values=metric,
        ).reindex(
            index=profiles,
            columns=[
                "raw",
                "reduced",
                "expanded",
            ],
        )

        matrix.index = [
            name.replace("_", " ").title()
            for name in matrix.index
        ]

        sns.heatmap(
            matrix,
            annot=True,
            fmt=formatting,
            cmap=colour,
            linewidths=0.5,
            ax=ax,
            cbar_kws={"shrink": 0.8},
        )

        ax.set_title(title)

        ax.set_xlabel("Feature specification")

        ax.set_ylabel("")

        ax.tick_params(
            axis="y",
            labelrotation=0,
        )

    fig.suptitle(
        "XGBoost boosting profile sensitivity — unweighted models",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    save_figure(fig, FIGURE_FILES[3])


# --------------------------------------------------
# Figure 36: training-validation gaps
# --------------------------------------------------


def plot_generalisation_gaps(data):

    frame = data["shortlist"].copy()

    frame = frame.sort_values(
        "mean_roc_auc",
        ascending=True,
    )

    positions = np.arange(len(frame))

    fig, ax = plt.subplots(
        figsize=(11, 7),
    )

    for i, row in enumerate(
        frame.to_dict("records")
    ):

        ax.plot(
            [
                row["mean_roc_auc"],
                row["mean_training_roc_auc"],
            ],
            [i, i],
            color="#BBBBBB",
            linewidth=2,
        )

    ax.scatter(
        frame["mean_training_roc_auc"],
        positions,
        color="#35618D",
        s=65,
        label="Training ROC-AUC",
        zorder=3,
    )

    ax.scatter(
        frame["mean_roc_auc"],
        positions,
        color="#429780",
        s=65,
        label="Validation ROC-AUC",
        zorder=3,
    )

    ax.set_yticks(
        positions,
        labels=[
            model_label(name)
            for name in frame["model"]
        ],
    )

    ax.set_xlabel("Mean ROC-AUC")

    ax.set_xlim(0.765, 0.85)

    ax.set_title(
        "Training and validation discrimination"
    )

    ax.legend(loc="lower right")

    fig.text(
        0.5, 0.01,
        "U = unweighted; B = balanced. "
        "Horizontal distances represent generalisation gaps.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    save_figure(fig, FIGURE_FILES[4])


# --------------------------------------------------
# Figure 37: Pareto frontier
# --------------------------------------------------


def plot_pareto_frontier(data):

    frame = data["leaderboard"]

    frame = frame.loc[
        frame["class_weight"].eq("none")
        & frame["family"].ne("dummy")
    ]

    pareto = data["pareto"]

    fig, ax = plt.subplots(
        figsize=(10, 7),
    )

    for family, subset in frame.groupby("family"):

        ax.scatter(
            subset["mean_roc_auc"],
            subset["pooled_brier_score"],
            s=subset["input_features"] * 3,
            color=FAMILY_COLOURS[family],
            alpha=0.45,
            edgecolor="white",
            label=FAMILY_LABELS[family],
        )

    ax.scatter(
        pareto["mean_roc_auc"],
        pareto["pooled_brier_score"],
        s=pareto["input_features"] * 3 + 100,
        facecolors="none",
        edgecolors="black",
        linewidths=2,
        label="Pareto-efficient",
        zorder=5,
    )

    for row in pareto.to_dict("records"):

        ax.annotate(
            model_label(row["model"]),
            (
                row["mean_roc_auc"],
                row["pooled_brier_score"],
            ),
            xytext=(
                -12,
                18 if row["specification"] == "reduced"
                else -24,
            ),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            arrowprops={
                "arrowstyle": "-",
                "color": "#666666",
            },
        )

    ax.set_xlabel(
        "Mean validation ROC-AUC (higher is better)"
    )

    ax.set_ylabel(
        "Pooled Brier score (lower is better)"
    )

    ax.set_title(
        "Multi-objective model selection"
    )

    ax.margins(x=0.08, y=0.15)

    ax.legend(loc="best")

    fig.text(
        0.5, 0.01,
        "Marker area reflects input predictor count. "
        "Pareto membership also incorporates average precision.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    save_figure(fig, FIGURE_FILES[5])


# --------------------------------------------------
# Figure 38: ROC curves
# --------------------------------------------------


def plot_shortlist_roc(data):

    predictions = data["predictions"]

    y = predictions[TARGET]

    fig, ax = plt.subplots(
        figsize=(10, 7),
    )

    colours = sns.color_palette(
        "tab10",
        n_colors=len(data["shortlist"]),
    )

    for i, row in enumerate(
        data["shortlist"].to_dict("records")
    ):

        name = row["model"]

        probabilities = predictions[name]

        fpr, tpr, _ = roc_curve(
            y, probabilities
        )

        auc = roc_auc_score(
            y, probabilities
        )

        ax.plot(
            fpr,
            tpr,
            color=colours[i],
            linestyle=model_style(row)["linestyle"],
            linewidth=1.6,
            label=(
                f"{model_label(name)}: "
                f"{auc:.4f}"
            ),
        )

    ax.plot(
        [0, 1],
        [0, 1],
        color="#999999",
        linestyle=":",
        label="No discrimination",
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.set_xlabel("False-positive rate")

    ax.set_ylabel("True-positive rate")

    ax.set_title(
        "ROC curves of shortlisted credit risk models"
    )

    ax.legend(
        loc="lower right",
        fontsize=8,
    )

    fig.tight_layout()

    save_figure(fig, FIGURE_FILES[6])


# --------------------------------------------------
# Figure 39: precision-recall curves
# --------------------------------------------------


def plot_shortlist_precision_recall(data):

    predictions = data["predictions"]

    y = predictions[TARGET]

    fig, ax = plt.subplots(
        figsize=(10, 7),
    )

    colours = sns.color_palette(
        "tab10",
        n_colors=len(data["shortlist"]),
    )

    for i, row in enumerate(
        data["shortlist"].to_dict("records")
    ):

        name = row["model"]

        probabilities = predictions[name]

        precision, recall, _ = (
            precision_recall_curve(
                y,
                probabilities,
            )
        )

        ap = average_precision_score(
            y, probabilities
        )

        ax.step(
            recall[::-1],
            precision[::-1],
            where="post",
            color=colours[i],
            linestyle=model_style(row)["linestyle"],
            linewidth=1.5,
            label=(
                f"{model_label(name)}: "
                f"{ap:.4f}"
            ),
        )

    ax.axhline(
        y.mean(),
        color="#999999",
        linestyle=":",
        label=f"Prevalence: {y.mean():.4f}",
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Precision-recall curves of shortlisted models"
    )

    ax.legend(
        loc="upper right",
        fontsize=8,
    )

    fig.tight_layout()

    save_figure(fig, FIGURE_FILES[7])


# --------------------------------------------------
# Figure 40: probability calibration
# --------------------------------------------------


def plot_shortlist_calibration(data):

    calibration = data["calibration"]

    shortlist = data["shortlist"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6.5),
        sharex=True,
        sharey=True,
    )

    for ax, weighting in zip(
        axes,
        ["none", "balanced"],
    ):

        selected = shortlist.loc[
            shortlist["class_weight"].eq(
                weighting
            )
        ]

        colours = sns.color_palette(
            "tab10",
            n_colors=len(selected),
        )

        for i, row in enumerate(
            selected.to_dict("records")
        ):

            name = row["model"]

            subset = calibration.loc[
                calibration["model"].eq(name)
            ].sort_values("bin")

            ax.plot(
                subset["mean_predicted_probability"],
                subset["observed_default_rate"],
                marker="o",
                markersize=4,
                color=colours[i],
                linewidth=1.5,
                label=model_label(name),
            )

        ax.plot(
            [0, 1],
            [0, 1],
            color="#999999",
            linestyle=":",
            label="Perfect calibration",
        )

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1)

        ax.set_xlabel(
            "Mean predicted probability"
        )

        ax.set_title(
            "Unweighted models"
            if weighting == "none"
            else "Balanced models"
        )

        ax.legend(
            fontsize=8,
            loc="upper left",
        )

    axes[0].set_ylabel(
        "Observed default proportion"
    )

    fig.suptitle(
        "Probability reliability before calibration",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Ten equal-width bins; empty bins omitted. "
        "Pooled development out-of-fold predictions.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.94]
    )

    save_figure(fig, FIGURE_FILES[8])


# --------------------------------------------------
# Figure 41: Brier skill
# --------------------------------------------------


def plot_brier_skill(data):

    frame = data["shortlist"].sort_values(
        "pooled_brier_skill_score"
    )

    values = (
        frame["pooled_brier_skill_score"]
        * 100
    )

    fig, ax = plt.subplots(
        figsize=(11, 7),
    )

    colours = [
        "#429780" if value >= 0
        else "#D97757"
        for value in values
    ]

    bars = ax.barh(
        [
            model_label(name)
            for name in frame["model"]
        ],
        values,
        color=colours,
        alpha=0.9,
    )

    ax.axvline(
        0,
        color="#777777",
        linewidth=1.2,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.2f}%"
            for value in values
        ],
        padding=4,
        fontsize=9,
    )

    ax.set_xlim(
        min(-10, values.min() - 3),
        max(27, values.max() + 4),
    )

    ax.set_xlabel(
        "Brier skill score relative to dummy (%)"
    )

    ax.set_title(
        "Probability quality relative to the dummy benchmark"
    )

    fig.tight_layout()

    save_figure(fig, FIGURE_FILES[9])


# --------------------------------------------------
# Figure 42: matched recall
# --------------------------------------------------


def plot_matched_recall(data):

    frame = data["matched"]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 7),
    )

    for ax, target in zip(
        axes,
        [0.40, 0.60, 0.80],
    ):

        subset = frame.loc[
            frame["target_recall"].eq(target)
        ].sort_values(
            "false_positives",
            ascending=False,
        )

        colours = subset["family"].map(
            FAMILY_COLOURS
        )

        bars = ax.barh(
            [
                model_label(name)
                for name in subset["model"]
            ],
            subset["false_positives"],
            color=colours,
            alpha=0.85,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:,}"
                for value in subset["false_positives"]
            ],
            padding=3,
            fontsize=8,
        )

        ax.set_xlim(
            0,
            subset["false_positives"].max() * 1.19,
        )

        ax.set_title(
            f"Target recall: {target:.0%}"
        )

        ax.set_xlabel(
            "False-positive customers"
        )

        ax.tick_params(
            axis="y",
            labelsize=8,
        )

        ax.xaxis.set_major_formatter(
            mticker.StrMethodFormatter(
                "{x:,.0f}"
            )
        )

    fig.suptitle(
        "Classification trade-offs at matched sensitivity",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Lower false-positive counts are preferred at matched recall. "
        "Thresholds are descriptive development operating points. "
        "Panel scales differ.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.94]
    )

    save_figure(fig, FIGURE_FILES[10])


# --------------------------------------------------
# Figure 43: prediction correlations
# --------------------------------------------------


def plot_prediction_correlations(data):

    names = data["shortlist"]["model"].tolist()

    matrix = data["correlations"].loc[
        names,
        names,
    ].copy()

    labels = [
        model_label(name)
        for name in names
    ]

    matrix.index = labels

    matrix.columns = labels

    mask = np.triu(
        np.ones(
            matrix.shape,
            dtype=bool,
        ),
        k=1,
    )

    fig, ax = plt.subplots(
        figsize=(12, 10),
    )

    sns.heatmap(
        matrix,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=float(
            matrix.to_numpy().min()
        ),
        vmax=1.0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 9},
        cbar_kws={
            "label": "Spearman correlation",
            "shrink": 0.8,
        },
        ax=ax,
    )

    ax.set_title(
        "Risk ranking agreement among shortlisted models"
    )

    ax.tick_params(
        axis="x",
        labelrotation=45,
    )

    ax.tick_params(
        axis="y",
        labelrotation=0,
    )

    plt.setp(
        ax.get_xticklabels(),
        ha="right",
    )

    fig.tight_layout()

    save_figure(fig, FIGURE_FILES[11])


# --------------------------------------------------
# Figure inventory
# --------------------------------------------------


def create_figure_inventory():

    records = []

    for filename in FIGURE_FILES:

        path = FIGURE_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty figure: {filename}"
            )

        with path.open("rb") as file:

            if file.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(
                    f"Invalid PNG signature: {filename}"
                )

        records.append({
            "figure": filename,
            "size_bytes": path.stat().st_size,
            "sha256": calculate_sha256(path),
            "resolution_dpi": 300,
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# Main visualisation pipeline
# --------------------------------------------------


def main():

    start = time.perf_counter()

    print(
        "\n=== OPTIMISED MODEL PERFORMANCE VISUALISATIONS ==="
    )

    metadata = verify_comparison_integrity()

    data = load_visualisation_data()

    print(
        f"Development customers: "
        f"{len(data['predictions']):,}"
    )

    print(
        f"Distinct configurations: "
        f"{len(data['leaderboard'])}"
    )

    print(
        f"Shortlisted models: "
        f"{len(data['shortlist'])}"
    )

    print(
        f"Pareto-efficient configurations: "
        f"{len(data['pareto'])}"
    )

    print("\n=== FIGURE GENERATION ===")

    plot_family_improvements(data)

    plot_logistic_sensitivity(data)

    plot_forest_sensitivity(data)

    plot_xgboost_sensitivity(data)

    plot_generalisation_gaps(data)

    plot_pareto_frontier(data)

    plot_shortlist_roc(data)

    plot_shortlist_precision_recall(data)

    plot_shortlist_calibration(data)

    plot_brier_skill(data)

    plot_matched_recall(data)

    plot_prediction_correlations(data)

    inventory = create_figure_inventory()

    if len(inventory) != 12:
        raise ValueError(
            "Incorrect figure inventory size."
        )

    inventory_path = (
        TABLE_DIR
        / "optimised_model_figure_inventory.csv"
    )

    inventory.to_csv(
        inventory_path,
        index=False,
    )

    figure_metadata = {
        "dataset": "development",
        "distinct_configurations": 118,
        "shortlisted_candidates": 10,
        "figures_generated": len(inventory),
        "resolution_dpi": 300,
        "new_models_trained": 0,
        "protected_test_records_used": metadata[
            "protected_test_records_used"
        ],
        "comparison_metadata_sha256": (
            calculate_sha256(
                TABLE_DIR
                / "optimised_model_comparison_metadata.json"
            )
        ),
        "figure_inventory_sha256": (
            calculate_sha256(inventory_path)
        ),
        "figures": inventory.to_dict("records"),
    }

    metadata_path = (
        TABLE_DIR
        / "optimised_model_visualisation_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            figure_metadata,
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n=== FIGURE INVENTORY ===")

    print(
        inventory[
            [
                "figure",
                "size_bytes",
                "resolution_dpi",
            ]
        ].to_string(index=False)
    )

    total_figures = len(
        list(FIGURE_DIR.glob("*.png"))
    )

    elapsed = time.perf_counter() - start

    print("\n=== MACHINE LEARNING VISUALISATION SUMMARY ===")

    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Optimisation integrity: PASSED")
    print("Comparison integrity: PASSED")

    print(
        f"Machine learning figures generated: "
        f"{len(inventory)}"
    )

    print(
        f"Total project PNG figures: "
        f"{total_figures}"
    )

    print("Export resolution: 300 DPI")
    print("PNG file signatures: VERIFIED")
    print("Figure inventory generated: YES")
    print("Visualisation metadata generated: YES")
    print("Empty figure files: 0")
    print("New models trained: 0")
    print("Protected test records used: 0")

    print(
        f"Total runtime: "
        f"{elapsed:.2f} seconds"
    )

    print(
        "Machine learning visualisations: PASSED"
    )


if __name__ == "__main__":
    main()
