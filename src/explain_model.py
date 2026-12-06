
"""Explain the final XGBoost model using SHAP."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.cross_validation import load_modelling_data
from src.preprocessing import get_transformed_feature_names

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
FIGURES = ROOT / "outputs/figures"
MODEL_PATH = ROOT / "outputs/models/final_xgboost.joblib"


def main():
    print("\n=== FINAL MODEL EXPLAINABILITY ===")

    pipeline = joblib.load(MODEL_PATH)

    # Use development data for interpretation.
    X, _, _, _ = load_modelling_data()

    sample = X.sample(n=2000, random_state=42)

    transformed = pipeline[:-1].transform(sample)
    names = get_transformed_feature_names(pipeline)

    features = pd.DataFrame(transformed, columns=names)

    estimator = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(
        estimator,
        model_output="raw",
    )

    explanation = explainer(features)

    values = np.asarray(explanation.values)

    assert values.shape == features.shape
    assert np.isfinite(values).all()

    # Verify SHAP additivity on the raw log-odds scale.
    margins = estimator.predict(
        transformed,
        output_margin=True,
    )

    reconstructed = (
        explanation.base_values + values.sum(axis=1)
    )

    np.testing.assert_allclose(
        reconstructed,
        margins,
        atol=1e-4,
        rtol=1e-4,
    )

    importance = pd.DataFrame({
        "feature": names,
        "mean_absolute_shap": np.abs(values).mean(axis=0),
        "mean_shap": values.mean(axis=0),
    }).sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    importance.to_csv(
        TABLES / "final_shap_importance.csv",
        index=False,
    )

    # Global feature importance.
    shap.plots.bar(
        explanation,
        max_display=15,
        show=False,
    )

    plt.title("Final XGBoost — global SHAP importance")
    plt.savefig(
        FIGURES / "44_shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    # Direction and distribution of feature effects.
    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False,
    )

    plt.title("Final XGBoost — SHAP feature effects")
    plt.savefig(
        FIGURES / "45_shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    print("\n=== TOP 15 PREDICTORS ===")
    print(
        importance.head(15)
        .round(6)
        .to_string(index=False)
    )

    print("\n=== EXPLAINABILITY SUMMARY ===")
    print(f"Development customers explained: {len(sample):,}")
    print(f"Transformed features: {len(names)}")
    print("SHAP additivity: PASSED")
    print("Importance table generated: YES")
    print("Figures generated: 2")
    print("New models trained: 0")
    print("Model explainability: PASSED")


if __name__ == "__main__":
    main()
