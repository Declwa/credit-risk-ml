
"""Central configuration for credit risk modelling features."""

from typing import Literal


RANDOM_STATE = 42

N_CV_SPLITS = 5

TARGET = "default_next_month"

ID_COLUMN = "customer_id"

DEMOGRAPHIC_COLUMNS = [
    "sex",
    "education",
    "marriage",
    "age",
]

EXCLUDED_COLUMNS = [
    ID_COLUMN,
    TARGET,
    *DEMOGRAPHIC_COLUMNS,
]

MONTHS = [
    "sep",
    "aug",
    "jul",
    "jun",
    "may",
    "apr",
]

REPAYMENT_COLUMNS = [
    f"repayment_status_{month}"
    for month in MONTHS
]

BILL_COLUMNS = [
    f"bill_amount_{month}"
    for month in MONTHS
]

PAYMENT_COLUMNS = [
    f"payment_amount_{month}"
    for month in MONTHS
]


# --------------------------------------------------
# Raw feature specification
# --------------------------------------------------

RAW_FEATURES = [
    "credit_limit",
    *REPAYMENT_COLUMNS,
    *BILL_COLUMNS,
    *PAYMENT_COLUMNS,
]


# --------------------------------------------------
# Engineered features
# --------------------------------------------------

ENGINEERED_FEATURES = [
    "utilisation_sep",
    "mean_utilisation",
    "max_utilisation",
    "utilisation_change",
    "non_positive_utilisation",
    "over_limit_months",
    "delinquent_months",
    "max_repayment_delay",
    "mean_repayment_delay",
    "recent_delinquency",
    "recent_consecutive_delinquency",
    "months_with_status_minus2",
    "months_with_status_zero",
    "zero_payment_months",
    "mean_monthly_payment",
    "payment_to_credit_limit",
    "bill_amount_change",
    "utilisation_delinquency_interaction",
]


# --------------------------------------------------
# Reduced feature specification
# --------------------------------------------------

REDUCED_FEATURES = [
    "credit_limit",
    "repayment_status_sep",
    "repayment_status_aug",
    "utilisation_sep",
    "mean_utilisation",
    "utilisation_change",
    "non_positive_utilisation",
    "over_limit_months",
    "delinquent_months",
    "recent_consecutive_delinquency",
    "months_with_status_minus2",
    "months_with_status_zero",
    "zero_payment_months",
    "mean_monthly_payment",
    "payment_to_credit_limit",
    "utilisation_delinquency_interaction",
]


# --------------------------------------------------
# Expanded feature specification
# --------------------------------------------------

EXPANDED_FEATURES = [
    *RAW_FEATURES,
    *ENGINEERED_FEATURES,
]


FEATURE_SETS = {
    "raw": RAW_FEATURES,
    "reduced": REDUCED_FEATURES,
    "expanded": EXPANDED_FEATURES,
}

FeatureSet = Literal[
    "raw",
    "reduced",
    "expanded",
]


# --------------------------------------------------
# Feature types for model-specific preprocessing
# --------------------------------------------------

CATEGORICAL_FEATURES = REPAYMENT_COLUMNS.copy()

BINARY_FEATURES = [
    "non_positive_utilisation",
    "recent_delinquency",
    "utilisation_delinquency_interaction",
]

NON_NEGATIVE_MONETARY_FEATURES = [
    "credit_limit",
    *PAYMENT_COLUMNS,
    "mean_monthly_payment",
]

SIGNED_MONETARY_FEATURES = [
    *BILL_COLUMNS,
    "bill_amount_change",
]

RATIO_FEATURES = [
    "utilisation_sep",
    "mean_utilisation",
    "max_utilisation",
    "utilisation_change",
    "payment_to_credit_limit",
]

COUNT_FEATURES = [
    "over_limit_months",
    "delinquent_months",
    "max_repayment_delay",
    "recent_consecutive_delinquency",
    "months_with_status_minus2",
    "months_with_status_zero",
    "zero_payment_months",
]

CONTINUOUS_FEATURES = [
    "mean_repayment_delay",
]


FEATURE_TYPES = {
    "categorical": CATEGORICAL_FEATURES,
    "binary": BINARY_FEATURES,
    "non_negative_monetary": NON_NEGATIVE_MONETARY_FEATURES,
    "signed_monetary": SIGNED_MONETARY_FEATURES,
    "ratio": RATIO_FEATURES,
    "count": COUNT_FEATURES,
    "continuous": CONTINUOUS_FEATURES,
}


def get_feature_names(
    specification: FeatureSet,
) -> list[str]:
    """Return a copy of the requested feature specification."""

    if specification not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature specification: {specification}"
        )

    return FEATURE_SETS[specification].copy()


def get_features_by_type(
    specification: FeatureSet,
) -> dict[str, list[str]]:
    """Return selected predictors grouped by feature type."""

    selected = get_feature_names(specification)

    return {
        feature_type: [
            feature
            for feature in features
            if feature in selected
        ]
        for feature_type, features in FEATURE_TYPES.items()
    }


def validate_feature_config() -> None:
    """Validate feature definitions and exclusions."""

    expected_counts = {
        "raw": 19,
        "reduced": 16,
        "expanded": 37,
    }

    if len(ENGINEERED_FEATURES) != 18:
        raise ValueError("Unexpected engineered feature count.")

    for name, features in FEATURE_SETS.items():

        if len(features) != expected_counts[name]:
            raise ValueError(
                f"Unexpected feature count: {name}"
            )

        if len(features) != len(set(features)):
            raise ValueError(
                f"Duplicate feature names: {name}"
            )

        if set(features).intersection(EXCLUDED_COLUMNS):
            raise ValueError(
                f"Excluded columns present: {name}"
            )

        if not set(features).issubset(EXPANDED_FEATURES):
            raise ValueError(
                f"Unknown predictors present: {name}"
            )

    typed_features = [
        feature
        for features in FEATURE_TYPES.values()
        for feature in features
    ]

    if len(typed_features) != len(set(typed_features)):
        raise ValueError(
            "Features assigned to multiple types."
        )

    if set(typed_features) != set(EXPANDED_FEATURES):
        raise ValueError(
            "Feature type definitions are incomplete."
        )

    if set(RAW_FEATURES).intersection(ENGINEERED_FEATURES):
        raise ValueError(
            "Raw and engineered feature names overlap."
        )


def main() -> None:
    """Validate and display the modelling configuration."""

    validate_feature_config()

    print("\n=== FEATURE SPECIFICATIONS ===")

    for name, features in FEATURE_SETS.items():
        print(f"\n{name.upper()}: {len(features)} features")

        for index, feature in enumerate(features, start=1):
            print(f"{index:02d}. {feature}")

    print("\n=== FEATURE TYPE DISTRIBUTION ===")

    for name in FEATURE_SETS:

        print(f"\n{name.upper()}:")

        groups = get_features_by_type(name)

        for feature_type, features in groups.items():
            print(f"{feature_type}: {len(features)}")

    print("\n=== EXCLUDED MODELLING VARIABLES ===")

    for column in EXCLUDED_COLUMNS:
        print(column)

    print("\n=== CONFIGURATION SUMMARY ===")
    print(f"Raw features: {len(RAW_FEATURES)}")
    print(f"Engineered features: {len(ENGINEERED_FEATURES)}")
    print(f"Reduced features: {len(REDUCED_FEATURES)}")
    print(f"Expanded features: {len(EXPANDED_FEATURES)}")
    print(f"Cross-validation folds: {N_CV_SPLITS}")
    print(f"Random state: {RANDOM_STATE}")
    print("Duplicate feature names: 0")
    print("Excluded variable leakage: 0")
    print("Feature configuration: PASSED")


if __name__ == "__main__":
    main()
