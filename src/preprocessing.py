
"""Model-specific preprocessing pipelines for credit risk prediction."""

from typing import Literal

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    RobustScaler,
)

from src.feature_config import (
    RAW_FEATURES,
    FeatureSet,
    get_features_by_type,
    get_feature_names,
)

from src.feature_engineering import (
    CreditRiskFeatureTransformer,
)

from src.eda_descriptive import load_development_data

from src.partition_integrity import (
    verify_partition_integrity,
)


ModelFamily = Literal[
    "logistic",
    "random_forest",
    "xgboost",
]

MODEL_FAMILIES = [
    "logistic",
    "random_forest",
    "xgboost",
]


def non_negative_log1p(X):
    """Apply log1p to non-negative numerical features."""

    values = np.asarray(X, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values before logarithmic transformation."
        )

    if (values < 0).any():
        raise ValueError(
            "Negative values supplied to non-negative log1p."
        )

    return np.log1p(values)


def signed_log1p(X):
    """Apply logarithmic transformation preserving signs."""

    values = np.asarray(X, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values before signed log transformation."
        )

    return np.sign(values) * np.log1p(
        np.abs(values)
    )


def build_categorical_encoder() -> OneHotEncoder:
    """Encode repayment statuses without imposing ordinal spacing."""

    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float64,
        drop=None,
    )


def build_log_pipeline(
    signed: bool = False,
) -> Pipeline:
    """Construct logarithmic transformation and scaling pipeline."""

    function = (
        signed_log1p
        if signed
        else non_negative_log1p
    )

    return Pipeline(
        steps=[
            (
                "log",
                FunctionTransformer(
                    func=function,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "scale",
                RobustScaler(),
            ),
        ]
    )


def build_logistic_preprocessor(
    specification: FeatureSet,
) -> ColumnTransformer:
    """Construct preprocessing for logistic regression."""

    groups = get_features_by_type(specification)

    transformers = []

    if groups["categorical"]:
        transformers.append(
            (
                "categorical",
                build_categorical_encoder(),
                groups["categorical"],
            )
        )

    if groups["non_negative_monetary"]:
        transformers.append(
            (
                "log_monetary",
                build_log_pipeline(signed=False),
                groups["non_negative_monetary"],
            )
        )

    if groups["signed_monetary"]:
        transformers.append(
            (
                "signed_log",
                build_log_pipeline(signed=True),
                groups["signed_monetary"],
            )
        )

    scaled_features = [
        *groups["ratio"],
        *groups["count"],
        *groups["continuous"],
    ]

    if scaled_features:
        transformers.append(
            (
                "scaled",
                RobustScaler(),
                scaled_features,
            )
        )

    if groups["binary"]:
        transformers.append(
            (
                "binary",
                "passthrough",
                groups["binary"],
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_tree_preprocessor(
    specification: FeatureSet,
) -> ColumnTransformer:
    """Construct preprocessing for tree-based models."""

    groups = get_features_by_type(specification)

    categorical = groups["categorical"]

    numerical = [
        feature
        for feature in get_feature_names(specification)
        if feature not in categorical
    ]

    transformers = []

    if categorical:
        transformers.append(
            (
                "categorical",
                build_categorical_encoder(),
                categorical,
            )
        )

    if numerical:
        transformers.append(
            (
                "numerical",
                "passthrough",
                numerical,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_preprocessing_pipeline(
    specification: FeatureSet = "expanded",
    model_family: ModelFamily = "logistic",
) -> Pipeline:
    """Create a complete feature engineering and preprocessing pipeline."""

    if model_family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unknown model family: {model_family}"
        )

    get_feature_names(specification)

    if model_family == "logistic":
        preprocessor = build_logistic_preprocessor(
            specification
        )

    else:
        preprocessor = build_tree_preprocessor(
            specification
        )

    return Pipeline(
        steps=[
            (
                "features",
                CreditRiskFeatureTransformer(
                    specification=specification,
                ),
            ),
            (
                "preprocessing",
                preprocessor,
            ),
        ]
    )


def build_model_pipeline(
    estimator,
    specification: FeatureSet = "expanded",
    model_family: ModelFamily = "logistic",
) -> Pipeline:
    """Combine feature engineering, preprocessing and an estimator."""

    preprocessing = build_preprocessing_pipeline(
        specification=specification,
        model_family=model_family,
    )

    return Pipeline(
        steps=[
            *preprocessing.steps,
            ("model", clone(estimator)),
        ]
    )


def get_transformed_feature_names(
    pipeline: Pipeline,
) -> list[str]:
    """Retrieve feature names from a fitted pipeline."""

    if "model" in pipeline.named_steps:
        preprocessing = pipeline[:-1]

    else:
        preprocessing = pipeline

    return [
        str(name)
        for name in preprocessing.get_feature_names_out()
    ]


def verify_transformed_matrix(
    X_transformed,
    feature_names: list[str],
    expected_rows: int,
) -> np.ndarray:
    """Check transformed matrix dimensions and numerical integrity."""

    matrix = np.asarray(
        X_transformed,
        dtype=float,
    )

    if matrix.ndim != 2:
        raise ValueError(
            "Transformed matrix must be two-dimensional."
        )

    if matrix.shape[0] != expected_rows:
        raise ValueError(
            "Preprocessing changed the number of records."
        )

    if matrix.shape[1] != len(feature_names):
        raise ValueError(
            "Transformed feature names do not match matrix."
        )

    if len(feature_names) != len(set(feature_names)):
        raise ValueError(
            "Duplicate transformed feature names."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Non-finite values after preprocessing."
        )

    return matrix


def main() -> None:
    """Verify preprocessing configurations without training a model."""

    verify_partition_integrity()

    df = load_development_data()

    X = df[RAW_FEATURES].copy()

    original = X.copy(deep=True)

    records = []

    print("\n=== PREPROCESSING VERIFICATION ===")
    print(f"Development records: {len(X):,}")
    print(f"Original predictors: {X.shape[1]}")

    for model_family in MODEL_FAMILIES:

        for specification in [
            "raw",
            "reduced",
            "expanded",
        ]:

            pipeline = build_preprocessing_pipeline(
                specification=specification,
                model_family=model_family,
            )

            transformed = pipeline.fit_transform(X)

            feature_names = get_transformed_feature_names(
                pipeline
            )

            matrix = verify_transformed_matrix(
                transformed,
                feature_names,
                expected_rows=len(X),
            )

            transformed_again = pipeline.transform(X)

            np.testing.assert_allclose(
                matrix,
                transformed_again,
            )

            records.append({
                "model_family": model_family,
                "specification": specification,
                "records": matrix.shape[0],
                "input_features": len(
                    get_feature_names(specification)
                ),
                "output_features": matrix.shape[1],
                "missing_values": int(
                    np.isnan(matrix).sum()
                ),
                "infinite_values": int(
                    np.isinf(matrix).sum()
                ),
                "status": "PASSED",
            })

    summary = pd.DataFrame(records)

    print("\n=== PREPROCESSING CONFIGURATIONS ===")
    print(summary.to_string(index=False))

    pd.testing.assert_frame_equal(
        X,
        original,
    )

    print("\n=== EXAMPLE TRANSFORMED FEATURE NAMES ===")

    example_pipeline = build_preprocessing_pipeline(
        specification="expanded",
        model_family="logistic",
    )

    example_pipeline.fit(X)

    names = get_transformed_feature_names(
        example_pipeline
    )

    for index, name in enumerate(names, start=1):
        print(f"{index:03d}. {name}")

    print("\n=== PREPROCESSING SUMMARY ===")
    print("Partition integrity: PASSED")
    print(f"Configurations verified: {len(summary)}")
    print("Missing values: 0")
    print("Infinite values: 0")
    print("Original inputs modified: NO")
    print("Records removed: 0")
    print("Models trained: 0")
    print("Preprocessing verification: PASSED")


if __name__ == "__main__":
    main()
