
"""Publication-quality visualisations of baseline model performance."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

from src.feature_config import TARGET

from src.partition_integrity import (
    verify_partition_integrity,
)

from src.cross_validation import (
    verify_cv_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs/tables"

FIGURE_DIR = PROJECT_ROOT / "outputs/figures"

PREDICTION_DIR = (
    PROJECT_ROOT / "data/processed/predictions"
)

MODEL_LABELS = {
    "dummy_prior": "Dummy prior",
    "logistic_raw_unweighted": "Raw unweighted",
    "logistic_reduced_unweighted": "Reduced unweighted",
    "logistic_expanded_unweighted": "Expanded unweighted",
    "logistic_raw_balanced": "Raw balanced",
    "logistic_reduced_balanced": "Reduced balanced",
    "logistic_expanded_balanced": "Expanded balanced",
}

MODEL_COLOURS = {
    "dummy_prior": "#888888",
    "logistic_raw_unweighted": "#90A9C1",
    "logistic_reduced_unweighted": "#429780",
    "logistic_expanded_unweighted": "#35618D",
    "logistic_raw_balanced": "#B89A78",
    "logistic_reduced_balanced": "#B56B91",
    "logistic_expanded_balanced": "#D97757",
}

MODEL_ORDER = list(MODEL_LABELS)

SELECTED_MODELS = [
    "logistic_reduced_unweighted",
    "logistic_expanded_unweighted",
    "logistic_reduced_balanced",
    "logistic_expanded_balanced",
]

FIGURE_FILES = [
    "22_baseline_roc_curves.png",
    "23_baseline_precision_recall_curves.png",
    "24_baseline_calibration.png",
    "25_baseline_discrimination.png",
    "26_baseline_confusion_matrices.png",
    "27_baseline_classification_metrics.png",
    "28_baseline_brier_skill.png",
    "29_baseline_threshold_sensitivity.png",
    "30_baseline_prediction_correlations.png",
    "31_baseline_probability_distributions.png",
]


sns.set_theme(
    style="whitegrid",
    context="notebook",
)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def calculate_sha256(path):
    """Calculate a file checksum."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_prediction_integrity():
    """Verify consolidated prediction metadata and file checksums."""

    verify_partition_integrity()
    verify_cv_integrity()

    metadata_path = (
        TABLE_DIR / "baseline_prediction_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["models"] == 7
    assert metadata["customers"] == 24000
    assert metadata["long_prediction_records"] == 168000

    assert metadata["protected_test_records_used"] == 0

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

    for filename, key in [
        ("cv_lock.json", "cv_lock_sha256"),
        ("partition_lock.json", "partition_lock_sha256"),
    ]:
        if calculate_sha256(TABLE_DIR / filename) != metadata[key]:
            raise ValueError(
                f"Lock checksum mismatch: {filename}"
            )

    print("Prediction integrity: PASSED")


def load_visualisation_data():
    """Load verified aggregate metrics and predictions."""

    verify_prediction_integrity()

    predictions = pd.read_csv(
        PREDICTION_DIR / "baseline_predictions_wide.csv",
        dtype={"profile_group": "uint64"},
    )

    leaderboard = pd.read_csv(
        TABLE_DIR / "baseline_leaderboard.csv"
    )

    calibration = pd.read_csv(
        TABLE_DIR / "baseline_calibration_comparison.csv"
    )

    thresholds = pd.read_csv(
        TABLE_DIR / "baseline_threshold_comparison.csv"
    )

    correlations = pd.read_csv(
        TABLE_DIR / "baseline_prediction_correlations.csv",
        index_col="model",
    )

    assert predictions.shape == (24000, 11)
    assert len(leaderboard) == 7
    assert len(thresholds) == 133
    assert correlations.shape == (7, 7)

    assert predictions[TARGET].sum() == 5308

    assert not predictions.isna().any().any()

    assert predictions["customer_id"].is_unique

    if set(leaderboard["model"]) != set(MODEL_ORDER):
        raise ValueError("Unexpected baseline model identifiers.")

    return (
        predictions,
        leaderboard,
        calibration,
        thresholds,
        correlations,
    )


def save_figure(fig, filename):
    """Save a high-resolution figure and release memory."""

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

    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(
            f"Figure export failed: {filename}"
        )

    print(f"Generated: {filename}")


def model_style(model):
    """Return a consistent line style for each configuration."""

    return {
        "color": MODEL_COLOURS[model],
        "linestyle": (
            "--"
            if model.endswith("_balanced")
            else "-"
        ),
        "linewidth": 2,
    }


# --------------------------------------------------
# Figure 22: ROC curves
# --------------------------------------------------


def plot_roc_curves(predictions):

    fig, ax = plt.subplots(figsize=(9, 7))

    y = predictions[TARGET]

    ax.plot(
        [0, 1],
        [0, 1],
        color="#AAAAAA",
        linestyle=":",
        linewidth=1.5,
        label="Random discrimination",
    )

    for model in MODEL_ORDER:

        probabilities = predictions[model]

        fpr, tpr, _ = roc_curve(
            y,
            probabilities,
        )

        auc = roc_auc_score(
            y,
            probabilities,
        )

        ax.plot(
            fpr,
            tpr,
            label=f"{MODEL_LABELS[model]} ({auc:.3f})",
            **model_style(model),
        )

    ax.set(
        title="Receiver operating characteristic curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(
        loc="lower right",
        frameon=True,
    )

    ax.text(
        0.02,
        0.98,
        "Pooled out-of-fold predictions (n = 24,000)",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[0],
    )


# --------------------------------------------------
# Figure 23: Precision-recall curves
# --------------------------------------------------


def plot_precision_recall_curves(predictions):

    fig, ax = plt.subplots(figsize=(9, 7))

    y = predictions[TARGET]

    prevalence = y.mean()

    ax.axhline(
        prevalence,
        color="#AAAAAA",
        linestyle=":",
        linewidth=1.5,
        label=f"Prevalence ({prevalence:.3f})",
    )

    for model in MODEL_ORDER:

        probabilities = predictions[model]

        precision, recall, _ = (
            precision_recall_curve(
                y,
                probabilities,
            )
        )

        ap = average_precision_score(
            y,
            probabilities,
        )

        ax.step(
            recall,
            precision,
            where="post",
            label=f"{MODEL_LABELS[model]} ({ap:.3f})",
            **model_style(model),
        )

    ax.set(
        title="Precision-recall curves",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(
        loc="upper right",
        frameon=True,
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[1],
    )


# --------------------------------------------------
# Figure 24: Calibration
# --------------------------------------------------


def plot_calibration(calibration):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        sharex=True,
        sharey=True,
    )

    groups = [
        (
            "Unweighted logistic models",
            [
                model
                for model in MODEL_ORDER
                if model.endswith("_unweighted")
            ],
        ),
        (
            "Balanced logistic models",
            [
                model
                for model in MODEL_ORDER
                if model.endswith("_balanced")
            ],
        ),
    ]

    for ax, (title, models) in zip(
        axes,
        groups,
    ):

        ax.plot(
            [0, 1],
            [0, 1],
            color="#AAAAAA",
            linestyle=":",
            label="Perfect calibration",
        )

        for model in models:

            subset = calibration.loc[
                calibration["model"].eq(model)
            ].sort_values(
                "mean_predicted_probability"
            )

            ax.plot(
                subset["mean_predicted_probability"],
                subset["observed_default_rate"],
                marker="o",
                markersize=5,
                label=MODEL_LABELS[model],
                **model_style(model),
            )

        ax.set(
            title=title,
            xlabel="Mean predicted probability",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )

        ax.legend(
            loc="upper left",
            frameon=True,
        )

    axes[0].set_ylabel(
        "Observed default rate"
    )

    fig.suptitle(
        "Probability calibration by class weighting",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[2],
    )


# --------------------------------------------------
# Figure 25: Discrimination comparison
# --------------------------------------------------


def plot_discrimination(leaderboard):

    ranked = leaderboard.sort_values(
        "mean_roc_auc",
        ascending=True,
    )

    labels = ranked["model"].map(
        MODEL_LABELS
    )

    colours = ranked["model"].map(
        MODEL_COLOURS
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        sharey=True,
    )

    metrics = [
        ("roc_auc", "Mean ROC-AUC"),
        ("average_precision", "Mean average precision"),
    ]

    for ax, (metric, title) in zip(
        axes,
        metrics,
    ):

        values = ranked[f"mean_{metric}"]

        errors = ranked[f"std_{metric}"]

        bars = ax.barh(
            labels,
            values,
            xerr=errors,
            color=colours,
            capsize=3,
            alpha=0.9,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.3f}"
                for value in values
            ],
            padding=8,
            fontsize=9,
        )

        ax.set(
            title=title,
            xlabel="Cross-validation score",
            xlim=(0, 1),
        )

        ax.grid(
            axis="y",
            visible=False,
        )

    fig.suptitle(
        "Baseline discriminatory performance",
        fontsize=16,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.01,
        "Error bars represent ±1 fold standard deviation, not confidence intervals.",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 0.95]
    )

    save_figure(
        fig,
        FIGURE_FILES[3],
    )


# --------------------------------------------------
# Figure 26: Confusion matrices
# --------------------------------------------------


def plot_confusion_matrices(leaderboard):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10),
    )

    for ax, model in zip(
        axes.ravel(),
        SELECTED_MODELS,
    ):

        row = leaderboard.loc[
            leaderboard["model"].eq(model)
        ].iloc[0]

        matrix = np.array([
            [
                row["true_negatives"],
                row["false_positives"],
            ],
            [
                row["false_negatives"],
                row["true_positives"],
            ],
        ], dtype=int)

        normalised = (
            matrix
            / matrix.sum(axis=1, keepdims=True)
        )

        annotations = np.empty(
            matrix.shape,
            dtype=object,
        )

        for i in range(2):
            for j in range(2):

                annotations[i, j] = (
                    f"{matrix[i, j]:,}\n"
                    f"({normalised[i, j]:.1%})"
                )

        sns.heatmap(
            normalised,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            square=True,
            linewidths=1,
            annot_kws={"fontsize": 12},
            xticklabels=[
                "Non-default",
                "Default",
            ],
            yticklabels=[
                "Non-default",
                "Default",
            ],
            ax=ax,
        )

        ax.set(
            title=MODEL_LABELS[model],
            xlabel="Predicted outcome",
            ylabel="Actual outcome",
        )

        ax.tick_params(
            axis="y",
            rotation=0,
        )

    fig.suptitle(
        "Out-of-fold confusion matrices at threshold 0.5",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[4],
    )


# --------------------------------------------------
# Figure 27: Classification metrics
# --------------------------------------------------


def plot_classification_metrics(leaderboard):

    metrics = {
        "mean_precision": "Precision",
        "mean_recall": "Recall",
        "mean_specificity": "Specificity",
        "mean_f1": "F1",
        "mean_balanced_accuracy": "Balanced accuracy",
        "mean_mcc": "MCC",
    }

    frame = (
        leaderboard.set_index("model")
        .loc[
            SELECTED_MODELS,
            list(metrics),
        ]
        .rename(
            index=MODEL_LABELS,
            columns=metrics,
        )
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    sns.heatmap(
        frame,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        linewidths=0.8,
        cbar_kws={"label": "Metric value"},
        ax=ax,
    )

    ax.set(
        title="Classification performance at threshold 0.5",
        xlabel="Evaluation metric",
        ylabel="",
    )

    ax.tick_params(
        axis="x",
        rotation=25,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[5],
    )


# --------------------------------------------------
# Figure 28: Brier skill score
# --------------------------------------------------


def plot_brier_skill(leaderboard):

    ranked = leaderboard.sort_values(
        "pooled_brier_skill_score"
    )

    scores = (
        ranked["pooled_brier_skill_score"]
        * 100
    )

    colours = [
        "#35618D"
        if score > 0
        else "#D97757"
        if score < 0
        else "#888888"
        for score in scores
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        ranked["model"].map(MODEL_LABELS),
        scores,
        color=colours,
    )

    ax.axvline(
        0,
        color="#555555",
        linewidth=1,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{score:+.2f}%"
            for score in scores
        ],
        padding=5,
    )

    ax.set(
        title="Probability prediction skill relative to dummy baseline",
        xlabel="Brier skill score (%)",
        xlim=(-12, 30),
    )

    ax.grid(
        axis="y",
        visible=False,
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[6],
    )


# --------------------------------------------------
# Figure 29: Threshold sensitivity
# --------------------------------------------------


def plot_threshold_sensitivity(thresholds):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 10),
        sharex=True,
        sharey=True,
    )

    metrics = [
        ("recall", "Recall"),
        ("precision", "Precision"),
        ("specificity", "Specificity"),
        ("f1", "F1 score"),
    ]

    for ax, (metric, title) in zip(
        axes.ravel(),
        metrics,
    ):

        for model in SELECTED_MODELS:

            subset = thresholds.loc[
                thresholds["model"].eq(model)
            ].sort_values("threshold")

            ax.plot(
                subset["threshold"],
                subset[metric],
                label=MODEL_LABELS[model],
                **model_style(model),
            )

        ax.axvline(
            0.5,
            color="#AAAAAA",
            linestyle=":",
        )

        ax.set(
            title=title,
            xlim=(0.05, 0.95),
            ylim=(0, 1.02),
        )

    for ax in axes[1]:
        ax.set_xlabel(
            "Classification threshold"
        )

    for ax in axes[:, 0]:
        ax.set_ylabel(
            "Metric value"
        )

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
    )

    fig.suptitle(
        "Classification sensitivity to decision thresholds",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0.07, 1, 0.95]
    )

    save_figure(
        fig,
        FIGURE_FILES[7],
    )


# --------------------------------------------------
# Figure 30: Prediction correlations
# --------------------------------------------------


def plot_prediction_correlations(correlations):

    frame = correlations.loc[
        MODEL_ORDER,
        MODEL_ORDER,
    ].rename(
        index=MODEL_LABELS,
        columns=MODEL_LABELS,
    )

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    sns.heatmap(
        frame,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.7,
        cbar_kws={
            "label": "Spearman correlation"
        },
        ax=ax,
    )

    ax.set_title(
        "Correlation between out-of-fold risk predictions",
        pad=16,
    )

    ax.tick_params(
        axis="x",
        rotation=40,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
    )

    plt.setp(
        ax.get_xticklabels(),
        ha="right",
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[8],
    )


# --------------------------------------------------
# Figure 31: Probability distributions
# --------------------------------------------------


def plot_probability_distributions(predictions):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        sharex=True,
        sharey=True,
    )

    bins = np.linspace(
        0,
        1,
        31,
    )

    for ax, model in zip(
        axes.ravel(),
        SELECTED_MODELS,
    ):

        for outcome, label, colour in [
            (0, "Non-default", "#35618D"),
            (1, "Default", "#D97757"),
        ]:

            values = predictions.loc[
                predictions[TARGET].eq(outcome),
                model,
            ]

            ax.hist(
                values,
                bins=bins,
                weights=np.full(
                    len(values),
                    1 / len(values),
                ),
                color=colour,
                alpha=0.55,
                label=label,
                edgecolor="white",
                linewidth=0.3,
            )

        ax.axvline(
            0.5,
            color="#555555",
            linestyle=":",
            linewidth=1.5,
        )

        ax.set(
            title=MODEL_LABELS[model],
            xlim=(0, 1),
        )

        ax.legend(
            loc="upper right",
            frameon=True,
        )

    for ax in axes[1]:

        ax.set_xlabel(
            "Predicted default probability"
        )

    for ax in axes[:, 0]:

        ax.set_ylabel(
            "Proportion within outcome group"
        )

    fig.suptitle(
        "Predicted probability distributions by observed outcome",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIGURE_FILES[9],
    )


def main():
    """Generate and verify all baseline model visualisations."""

    print("\n=== BASELINE PERFORMANCE VISUALISATIONS ===")

    (
        predictions,
        leaderboard,
        calibration,
        thresholds,
        correlations,
    ) = load_visualisation_data()

    print(f"Development customers: {len(predictions):,}")
    print(f"Model configurations: {len(leaderboard)}")
    print(f"Threshold comparisons: {len(thresholds)}")

    print("\n=== FIGURE GENERATION ===")

    plot_roc_curves(predictions)

    plot_precision_recall_curves(predictions)

    plot_calibration(calibration)

    plot_discrimination(leaderboard)

    plot_confusion_matrices(leaderboard)

    plot_classification_metrics(leaderboard)

    plot_brier_skill(leaderboard)

    plot_threshold_sensitivity(thresholds)

    plot_prediction_correlations(correlations)

    plot_probability_distributions(predictions)

    # --------------------------------------------------
    # Generate figure inventory
    # --------------------------------------------------

    inventory = []

    for filename in FIGURE_FILES:

        path = FIGURE_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty figure: {filename}"
            )

        inventory.append({
            "figure": filename,
            "size_bytes": path.stat().st_size,
            "sha256": calculate_sha256(path),
            "resolution_dpi": 300,
        })

    inventory = pd.DataFrame(inventory)

    inventory.to_csv(
        TABLE_DIR / "baseline_figure_inventory.csv",
        index=False,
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

    print("\n=== VISUALISATION SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Cross-validation integrity: PASSED")
    print("Prediction integrity: PASSED")
    print(f"Baseline figures generated: {len(inventory)}")
    print(f"Total project PNG figures: {total_figures}")
    print("Export resolution: 300 DPI")
    print("Figure inventory generated: YES")
    print("Empty figure files: 0")
    print("New models trained: 0")
    print("Protected test records used: 0")
    print("Baseline visualisations: PASSED")


if __name__ == "__main__":
    main()
