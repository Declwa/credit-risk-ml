
"""Reusable feature engineering for credit risk modelling."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.feature_config import (
    RAW_FEATURES,
    ENGINEERED_FEATURES,
    REPAYMENT_COLUMNS,
    BILL_COLUMNS,
    PAYMENT_COLUMNS,
    MONTHS,
    FeatureSet,
    get_feature_names,
    validate_feature_config,
    TARGET,
    EXCLUDED_COLUMNS,
)

from src.eda_descriptive import load_development_data
from src.partition_integrity import verify_partition_integrity


def validate_model_inputs(X: pd.DataFrame) -> None:
    """Validate original financial predictors."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Model inputs must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("Model inputs contain no records.")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate input column names.")

    if set(X.columns) != set(RAW_FEATURES):
        missing = set(RAW_FEATURES) - set(X.columns)
        unexpected = set(X.columns) - set(RAW_FEATURES)

        raise ValueError(
            f"Invalid input schema. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )

    if X.isna().any().any():
        raise ValueError("Model inputs contain missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X.dtypes
    ):
        raise ValueError("Non-numeric model inputs detected.")

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite model inputs detected.")

    if not X["credit_limit"].gt(0).all():
        raise ValueError("Credit limits must be positive.")

    if not X[PAYMENT_COLUMNS].ge(0).all().all():
        raise ValueError("Negative payment amounts detected.")

    if not (
        X[REPAYMENT_COLUMNS]
        .isin(range(-2, 10))
        .all()
        .all()
    ):
        raise ValueError("Invalid repayment status codes.")


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Generate deterministic, customer-level financial features."""

    validate_model_inputs(X)

    result = X[RAW_FEATURES].copy()

    # --------------------------------------------------
    # Credit utilisation
    # --------------------------------------------------

    utilisation = result[BILL_COLUMNS].div(
        result["credit_limit"],
        axis=0,
    )

    utilisation.columns = MONTHS

    result["utilisation_sep"] = utilisation["sep"]

    result["mean_utilisation"] = (
        utilisation.mean(axis=1)
    )

    result["max_utilisation"] = (
        utilisation.max(axis=1)
    )

    result["utilisation_change"] = (
        utilisation["sep"] - utilisation["apr"]
    )

    result["non_positive_utilisation"] = (
        result["mean_utilisation"].le(0).astype(int)
    )

    result["over_limit_months"] = (
        utilisation.gt(1).sum(axis=1)
    )

    # --------------------------------------------------
    # Repayment behaviour
    # --------------------------------------------------

    repayment = result[REPAYMENT_COLUMNS]

    delinquent = repayment.gt(0)

    positive_delays = repayment.clip(lower=0)

    result["delinquent_months"] = (
        delinquent.sum(axis=1)
    )

    result["max_repayment_delay"] = (
        positive_delays.max(axis=1)
    )

    result["mean_repayment_delay"] = (
        positive_delays.mean(axis=1)
    )

    result["recent_delinquency"] = (
        result["repayment_status_sep"]
        .gt(0)
        .astype(int)
    )

    result["recent_consecutive_delinquency"] = (
        delinquent.astype(int)
        .cumprod(axis=1)
        .sum(axis=1)
    )

    result["months_with_status_minus2"] = (
        repayment.eq(-2).sum(axis=1)
    )

    result["months_with_status_zero"] = (
        repayment.eq(0).sum(axis=1)
    )

    # --------------------------------------------------
    # Payment behaviour
    # --------------------------------------------------

    payments = result[PAYMENT_COLUMNS]

    result["zero_payment_months"] = (
        payments.eq(0).sum(axis=1)
    )

    result["mean_monthly_payment"] = (
        payments.mean(axis=1)
    )

    result["payment_to_credit_limit"] = (
        result["mean_monthly_payment"]
        / result["credit_limit"]
    )

    # --------------------------------------------------
    # Financial trends
    # --------------------------------------------------

    result["bill_amount_change"] = (
        result["bill_amount_sep"]
        - result["bill_amount_apr"]
    )

    # --------------------------------------------------
    # Interaction features
    # --------------------------------------------------

    result["utilisation_delinquency_interaction"] = (
        result["non_positive_utilisation"]
        * result["delinquent_months"].gt(0).astype(int)
    )

    # --------------------------------------------------
    # Feature integrity
    # --------------------------------------------------

    expected_columns = [
        *RAW_FEATURES,
        *ENGINEERED_FEATURES,
    ]

    result = result[expected_columns]

    if len(result) != len(X):
        raise ValueError("Feature engineering changed row count.")

    if not result.index.equals(X.index):
        raise ValueError("Feature engineering changed row alignment.")

    if not np.isfinite(
        result.to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid engineered feature values.")

    return result


class CreditRiskFeatureTransformer(
    TransformerMixin,
    BaseEstimator,
):
    """Generate and select credit risk modelling features."""

    def __init__(
        self,
        specification: FeatureSet = "expanded",
    ):
        self.specification = specification

    def fit(self, X: pd.DataFrame, y=None):
        """Validate inputs and establish output feature names."""

        validate_feature_config()
        validate_model_inputs(X)

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object,
        )

        self.n_features_in_ = X.shape[1]

        self.output_features_ = get_feature_names(
            self.specification
        )

        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate the selected feature specification."""

        check_is_fitted(
            self,
            attributes=["output_features_"],
        )

        validate_model_inputs(X)

        if self.specification == "raw":
            result = X[RAW_FEATURES].copy()
        else:
            result = engineer_features(X)

        return result[self.output_features_].copy()

    def get_feature_names_out(
        self,
        input_features=None,
    ) -> np.ndarray:
        """Return output feature names for pipeline inspection."""

        check_is_fitted(
            self,
            attributes=["output_features_"],
        )

        if input_features is not None:
            if not np.array_equal(
                input_features,
                self.feature_names_in_,
            ):
                raise ValueError(
                    "Input feature names do not match fitted names."
                )

        return np.asarray(
            self.output_features_,
            dtype=object,
        )


def main() -> None:
    """Verify feature engineering using development data only."""

    verify_partition_integrity()

    df = load_development_data()

    X = df[RAW_FEATURES].copy()
    y = df[TARGET].copy()

    original = X.copy(deep=True)

    print("\n=== FEATURE ENGINEERING ===")
    print(f"Development records: {len(X):,}")
    print(f"Original predictors: {X.shape[1]}")
    print(f"Default cases: {y.sum():,}")

    for specification in ["raw", "reduced", "expanded"]:

        transformer = CreditRiskFeatureTransformer(
            specification=specification,
        )

        transformed = transformer.fit_transform(X, y)

        expected = get_feature_names(specification)

        if list(transformed.columns) != expected:
            raise ValueError("Unexpected output feature names.")

        if set(transformed.columns).intersection(
            EXCLUDED_COLUMNS
        ):
            raise ValueError("Excluded variable leakage.")

        if not transformed.index.equals(X.index):
            raise ValueError("Row alignment changed.")

        print(f"\n=== {specification.upper()} SPECIFICATION ===")
        print(f"Records: {len(transformed):,}")
        print(f"Features: {transformed.shape[1]}")
        print(
            f"Missing values: "
            f"{transformed.isna().sum().sum():,}"
        )
        print(
            f"Infinite values: "
            f"{np.isinf(transformed.to_numpy(dtype=float)).sum():,}"
        )
        print("Feature names: VERIFIED")
        print("Excluded variable leakage: 0")

    engineered = engineer_features(X)

    print("\n=== ENGINEERED FEATURE STATISTICS ===")

    print(
        engineered[ENGINEERED_FEATURES]
        .describe()
        .T[["mean", "std", "min", "50%", "max"]]
        .round(4)
        .to_string()
    )

    pd.testing.assert_frame_equal(X, original)

    print("\n=== FEATURE ENGINEERING SUMMARY ===")
    print("Partition integrity: PASSED")
    print("Raw features: 19")
    print("Reduced features: 16")
    print("Expanded features: 37")
    print("Engineered features: 18")
    print("Original inputs modified: NO")
    print("Records removed: 0")
    print("Feature engineering: PASSED")


if __name__ == "__main__":
    main()
