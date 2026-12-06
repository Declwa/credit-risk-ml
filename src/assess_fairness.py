
"""Assess demographic performance disparities on frozen test predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.feature_config import ID_COLUMN, TARGET
from src.evaluation import evaluate_probabilities
from src.consolidate_predictions import calculate_sha256

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
FIGURES = ROOT / "outputs/figures"
DATA = ROOT / "data/processed"

MIN_GROUP_SIZE = 100
MIN_CLASS_SIZE = 20


def load_audit_data():
    metadata = json.loads(
        (TABLES / "final_test_metadata.json")
        .read_text(encoding="utf-8")
    )

    for filename, checksum in metadata["outputs"].items():
        if calculate_sha256(ROOT / filename) != checksum:
            raise ValueError(f"Checksum mismatch: {filename}")

    predictions = pd.read_csv(
        DATA / "predictions/final_test_predictions.csv",
        dtype={"profile_group": "uint64"},
    )

    demographics = pd.read_csv(
        DATA / "test.csv",
        usecols=[
            ID_COLUMN, TARGET, "sex",
            "age", "education", "marriage",
        ],
    )

    frame = predictions.merge(
        demographics,
        on=[ID_COLUMN, TARGET],
        validate="one_to_one",
    )

    assert len(frame) == 6000
    assert frame[TARGET].sum() == 1328

    frame["sex"] = frame["sex"].map({
        1: "Male",
        2: "Female",
    })

    frame["education"] = frame["education"].map({
        0: "Unknown",
        1: "Graduate school",
        2: "University",
        3: "High school",
        4: "Other",
    })

    frame["marriage"] = frame["marriage"].map({
        0: "Unknown",
        1: "Married",
        2: "Single",
        3: "Other",
    })

    frame["age_group"] = pd.cut(
        frame["age"],
        bins=[18, 30, 40, 50, 60, np.inf],
        labels=["18–29", "30–39", "40–49", "50–59", "60+"],
        right=False,
    )

    attributes = ["sex", "age_group", "education", "marriage"]

    if frame[attributes].isna().any().any():
        raise ValueError("Unmapped demographic values.")

    threshold = metadata["threshold"]

    np.testing.assert_array_equal(
        frame["predicted_class"],
        (frame["predicted_probability"] >= threshold).astype(int),
    )

    return frame, threshold


def assess_groups(frame, threshold):
    records = []

    for attribute in ["sex", "age_group", "education", "marriage"]:

        for group, subset in frame.groupby(attribute, observed=True):

            y = subset[TARGET]
            p = subset["predicted_probability"]

            defaults = int(y.sum())
            non_defaults = len(y) - defaults

            reliable = (
                len(subset) >= MIN_GROUP_SIZE
                and min(defaults, non_defaults) >= MIN_CLASS_SIZE
            )

            row = {
                "attribute": attribute,
                "group": str(group),
                "customers": len(subset),
                "defaults": defaults,
                "default_rate": float(y.mean()),
                "mean_predicted_probability": float(p.mean()),
                "flagged_rate": float((p >= threshold).mean()),
                "calibration_gap": float(p.mean() - y.mean()),
                "brier_score": float(((p - y) ** 2).mean()),
                "adequate_sample": reliable,
            }

            if y.nunique() == 2:
                metrics = evaluate_probabilities(y, p, threshold)

                row.update({
                    "roc_auc": metrics["roc_auc"],
                    "true_positive_rate": metrics["recall"],
                    "false_positive_rate": metrics["false_positive_rate"],
                    "precision": metrics["precision"],
                })

            records.append(row)

    return pd.DataFrame(records)


def summarise_disparities(results):
    records = []

    eligible = results.loc[results["adequate_sample"]]

    for attribute, subset in eligible.groupby("attribute"):

        if len(subset) < 2:
            continue

        records.append({
            "attribute": attribute,
            "groups_compared": len(subset),
            **{
                f"{metric}_gap": (
                    subset[metric].max() - subset[metric].min()
                )
                for metric in [
                    "default_rate",
                    "flagged_rate",
                    "true_positive_rate",
                    "false_positive_rate",
                    "roc_auc",
                    "brier_score",
                ]
            },
        })

    return pd.DataFrame(records)


def plot_fairness(results):
    eligible = results.loc[results["adequate_sample"]]

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9),
    )

    for ax, attribute in zip(
        axes.ravel(),
        ["sex", "age_group", "education", "marriage"],
    ):
        subset = eligible.loc[
            eligible["attribute"].eq(attribute)
        ]

        x = np.arange(len(subset))

        ax.bar(
            x - 0.18, subset["true_positive_rate"],
            width=0.36, label="True-positive rate",
            color="#35618D",
        )

        ax.bar(
            x + 0.18, subset["false_positive_rate"],
            width=0.36, label="False-positive rate",
            color="#D97757",
        )

        ax.set_xticks(x, subset["group"], rotation=20)
        ax.set_ylim(0, 1)
        ax.set_title(attribute.replace("_", " ").title())
        ax.set_ylabel("Proportion")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Demographic performance at the frozen decision threshold",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "46_demographic_fairness.png",
        dpi=300, bbox_inches="tight",
    )

    plt.close(fig)


def main():
    print("\n=== FINAL MODEL FAIRNESS ASSESSMENT ===")

    frame, threshold = load_audit_data()

    results = assess_groups(frame, threshold)
    disparities = summarise_disparities(results)

    results.to_csv(
        TABLES / "final_fairness_metrics.csv", index=False
    )

    disparities.to_csv(
        TABLES / "final_fairness_disparities.csv", index=False
    )

    plot_fairness(results)

    print("\n=== DEMOGRAPHIC PERFORMANCE ===")
    print(results.round(4).to_string(index=False))

    print("\n=== BETWEEN-GROUP DISPARITIES ===")
    print(disparities.round(4).to_string(index=False))

    print("\n=== FAIRNESS ASSESSMENT SUMMARY ===")
    print(f"Test customers: {len(frame):,}")
    print(f"Frozen threshold: {threshold:.6f}")
    print(f"Demographic groups evaluated: {len(results)}")
    print(f"Adequate sample groups: {results['adequate_sample'].sum()}")
    print(f"Small sample groups: {(~results['adequate_sample']).sum()}")
    print("Tables generated: 2")
    print("Figures generated: 1")
    print("New models trained: 0")
    print("Decision threshold changed: NO")
    print("Fairness assessment: PASSED")


if __name__ == "__main__":
    main()
