
# Feature Engineering and Modelling Preprocessing

## 1. Overview

The feature engineering framework transforms historical
credit card financial and repayment observations into
reproducible machine learning inputs.

The primary objectives are to:

- Evaluate the predictive contribution of engineered features.
- Compare alternative feature specifications.
- Reduce unnecessary predictor redundancy.
- Preserve interpretable financial characteristics.
- Prevent data leakage during model development.
- Support reproducible model comparison and interpretation.

The framework is implemented using scikit-learn-compatible
transformers and model-specific preprocessing pipelines.

## 2. Dataset Integrity

The original dataset contains 30,000 customers.

| Partition | Records | Percentage |
|---|---:|---:|
| Development | 24,000 | 80% |
| Protected test | 6,000 | 20% |

Dataset partitions were generated using stratified group
partitioning with random state 42.

Identical financial predictor profiles were assigned
to the same partition.

No customer identifiers or identical financial profiles
overlap between the development and test datasets.

### 2.1 Frozen Dataset Partitions

SHA-256 checksums are recorded in:

`outputs/tables/partition_lock.json`

The integrity framework verifies:

- Original processed dataset.
- Development dataset.
- Protected test dataset.
- Partition manifest.

Dataset files must remain unchanged throughout
model development.

The partition lock detects modifications but does not
provide file access restrictions.

## 3. Predictor Eligibility

The primary models use financial and repayment
information available before the default outcome.

The following variables are excluded from prediction:

| Variable | Reason |
|---|---|
| customer_id | Identifier rather than financial predictor |
| default_next_month | Prediction target |
| sex | Reserved for fairness assessment |
| age | Reserved for fairness assessment |
| education | Reserved for fairness assessment |
| marriage | Reserved for fairness assessment |

Demographic information remains available for
subsequent subgroup performance analysis.

Excluding demographic variables does not guarantee
algorithmic fairness because financial characteristics
may act as demographic proxies.

## 4. Feature Specifications

Three predefined feature specifications will be compared.

| Specification | Original predictors | Engineered predictors | Total |
|---|---:|---:|---:|
| Raw | 19 | 0 | 19 |
| Reduced | 3 | 13 | 16 |
| Expanded | 19 | 18 | 37 |

### 4.1 Raw Specification

The raw specification provides a reference configuration.

It contains:

- Granted credit limit.
- Six monthly repayment status variables.
- Six monthly statement balance variables.
- Six monthly payment amount variables.

This configuration allows the incremental contribution
of engineered predictors to be investigated.

### 4.2 Reduced Specification

The reduced specification contains selected original
predictors and interpretable engineered features.

| Feature |
|---|
| credit_limit |
| repayment_status_sep |
| repayment_status_aug |
| utilisation_sep |
| mean_utilisation |
| utilisation_change |
| non_positive_utilisation |
| over_limit_months |
| delinquent_months |
| recent_consecutive_delinquency |
| months_with_status_minus2 |
| months_with_status_zero |
| zero_payment_months |
| mean_monthly_payment |
| payment_to_credit_limit |
| utilisation_delinquency_interaction |

This specification aims to reduce reliance on highly
correlated monthly financial observations while preserving
information concerning repayment behaviour and borrowing
exposure.

### 4.3 Expanded Specification

The expanded specification combines all 19 original
predictors with 18 engineered features.

It intentionally retains some correlated predictors
to investigate whether their inclusion improves
cross-validated predictive performance.

The specifications are analyst-defined candidates informed
by exploratory analysis, rather than empirically optimal
feature selections.

## 5. Engineered Feature Definitions

All engineered features are calculated independently
for each customer using April to September 2005
financial observations.

No outcome values or population-level statistics are
required for these deterministic calculations.

### 5.1 Credit Utilisation

Monthly utilisation is defined as:

Monthly statement balance / granted credit limit

This is a statement-balance-to-credit-limit proxy rather
than a verified operational credit utilisation measure.

| Feature | Definition |
|---|---|
| utilisation_sep | September statement balance divided by credit limit |
| mean_utilisation | Arithmetic mean of six monthly utilisation ratios |
| max_utilisation | Maximum monthly utilisation ratio |
| utilisation_change | September utilisation minus April utilisation |
| non_positive_utilisation | Indicator that mean utilisation is zero or negative |
| over_limit_months | Number of months with utilisation greater than one |

Negative balances and utilisation exceeding 100%
are preserved.

Exploratory analysis identified elevated default prevalence
among customers with both non-positive and very high
mean utilisation.

### 5.2 Repayment Behaviour

Delinquency is defined as a repayment status code
greater than zero.

| Feature | Definition |
|---|---|
| delinquent_months | Number of months with positive repayment delay codes |
| max_repayment_delay | Maximum repayment delay after clipping negative codes to zero |
| mean_repayment_delay | Mean repayment delay across six months after clipping negative codes to zero |
| recent_delinquency | Indicator of a positive September repayment delay |
| recent_consecutive_delinquency | Consecutive positive delay codes starting in September and moving backwards |
| months_with_status_minus2 | Number of months with repayment status code -2 |
| months_with_status_zero | Number of months with repayment status code 0 |

Undocumented repayment codes -2 and 0 remain
distinct in the original categorical predictors.

Clipping is used only for derived numerical delay
summaries and does not modify original repayment codes.

Historical repayment behaviour exhibited the strongest
univariate associations with subsequent default.

### 5.3 Payment Behaviour

| Feature | Definition |
|---|---|
| zero_payment_months | Number of months recording zero payment |
| mean_monthly_payment | Arithmetic mean of six monthly payment amounts |
| payment_to_credit_limit | Mean monthly payment divided by credit limit |

Zero payments do not necessarily indicate missed
repayments.

### 5.4 Financial Trends

| Feature | Definition |
|---|---|
| bill_amount_change | September statement balance minus April statement balance |

This feature describes changes in statement balances
rather than verified changes in outstanding principal.

### 5.5 Interaction Features

The utilisation_delinquency_interaction feature equals:

Non-positive mean utilisation indicator multiplied
by an indicator of at least one delinquent month.

The interaction was motivated by exploratory evidence
of differing default prevalence across utilisation and
repayment behaviour groups.

It does not establish a causal or statistically
significant interaction.

## 6. Predictor Redundancy

Exploratory analysis identified 19 predictor pairs with
absolute Spearman correlations of at least 0.85.

Total payments were excluded because they are exactly
proportional to mean monthly payment.

Summed monthly statement balances were excluded because
the same outstanding balance may carry forward between
months.

Other correlated predictors are retained selectively
for empirical comparison.

Regularisation and alternative feature specifications
will be evaluated during model development.

## 7. Feature Engineering Implementation

The reusable CreditRiskFeatureTransformer implements:

- BaseEstimator.
- TransformerMixin.
- fit().
- transform().
- get_feature_names_out().

The transformer accepts exactly the 19 original
financial predictors.

Input validation checks:

- DataFrame input type.
- Expected column names.
- Duplicate column names.
- Numeric data types.
- Missing values.
- Non-finite numerical values.
- Positive credit limits.
- Non-negative payment amounts.
- Valid repayment status codes.

The transformer preserves row count, row alignment
and original input values.

### 7.1 Verified Feature Statistics

| Feature | Development statistic |
|---|---:|
| Mean September utilisation | 42.40% |
| Non-positive mean utilisation prevalence | 3.47% |
| September delinquency prevalence | 22.48% |
| Mean delinquent months | 0.8330 |
| Mean zero-payment months | 1.2266 |
| Mean monthly payment (NTD) | 5,283.7250 |
| Maximum observed monthly utilisation | 1,068.86% |

All three feature configurations retained 24,000
development records without missing or infinite values.

## 8. Model-Specific Preprocessing

### 8.1 Logistic Regression

| Feature type | Transformation |
|---|---|
| Repayment status | One-hot encoding |
| Non-negative monetary | log1p followed by robust scaling |
| Signed monetary | Signed log1p followed by robust scaling |
| Utilisation and payment ratios | Robust scaling |
| Count variables | Robust scaling |
| Continuous delay summaries | Robust scaling |
| Binary indicators | Passthrough |

The signed logarithmic transformation is defined as:

sign(x) * log(1 + abs(x))

This transformation preserves the direction of
negative financial observations.

RobustScaler uses training medians and interquartile
ranges, with safeguards for zero-scale features.

Robust scaling does not remove or cap extreme
observations.

### 8.2 Random Forest and XGBoost

Repayment status variables are one-hot encoded.

All other numerical predictors retain their original
values without logarithmic transformations or scaling.

Tree-based models can represent non-linear relationships
and interactions without requiring standardised inputs.

### 8.3 Categorical Encoding

Repayment status codes are treated as categorical
variables rather than imposing equal numerical spacing
between all source codes.

OneHotEncoder is configured with:

- handle_unknown="ignore"
- sparse_output=False
- drop=None

Unseen repayment categories are represented by an
all-zero encoding for their corresponding variable.

Dense encoding was selected for interoperability
and downstream model interpretation.

### 8.4 Verified Feature Dimensions

| Specification | Before encoding | After encoding |
|---|---:|---:|
| Raw | 19 | 77 |
| Reduced | 16 | 36 |
| Expanded | 37 | 95 |

All nine combinations of feature specification
and model family passed preprocessing verification.

These dimensions were observed when fitting
preprocessing on the complete development dataset.

Training-fold dimensions may differ if rare
repayment categories are absent.

The verification pipelines were disposable and will
not be reused for cross-validated model training.

## 9. Group-Aware Cross-Validation

Model development uses five-fold StratifiedGroupKFold
cross-validation with shuffling and random state 42.

Financial profile groups are derived from the original
19 financial predictors.

The development dataset contains 23,368 unique
financial profiles across 24,000 observations.

Identical financial profiles remain together within
each validation assignment.

### 9.1 Verified Fold Distribution

| Fold | Training records | Validation records | Validation defaults | Default rate |
|---|---:|---:|---:|---:|
| 1 | 19,196 | 4,804 | 1,063 | 22.1274% |
| 2 | 19,188 | 4,812 | 1,068 | 22.1945% |
| 3 | 19,206 | 4,794 | 1,059 | 22.0901% |
| 4 | 19,205 | 4,795 | 1,059 | 22.0855% |
| 5 | 19,205 | 4,795 | 1,059 | 22.0855% |

Overall development default prevalence is 22.1167%.

The maximum absolute validation prevalence deviation
is approximately 0.0778 percentage points.

### 9.2 Validation Integrity

| Integrity measure | Result |
|---|---|
| Total validation observations | 24,000 |
| Total validation defaults | 5,308 |
| Validation coverage | 100% |
| Financial profile overlap | 0 |
| Protected test records used for CV | 0 |
| Fold reproducibility | Passed |

Each development observation appears in a validation
fold exactly once.

### 9.3 Frozen Cross-Validation Assignments

The framework generates:

- data/processed/cv_fold_manifest.csv
- outputs/tables/cv_fold_summary.csv
- outputs/tables/cv_lock.json

The CV lock records SHA-256 checksums linking the
validation assignments to the frozen development data.

Every primary model comparison will use identical
validation assignments.

Nested or additional development-only splits may be
required for calibration and unbiased assessment of
model selection procedures.

## 10. Data Leakage Prevention

The modelling framework incorporates the following
safeguards:

| Risk | Safeguard |
|---|---|
| Target leakage | Explicit financial input schema |
| Identifier leakage | Customer ID excluded from predictors |
| Direct demographic input | Demographic variables excluded |
| Duplicate-profile leakage | Group-aware partitioning |
| Preprocessing leakage | Fold-specific fitting |
| Dataset modification | SHA-256 partition lock |
| Inconsistent validation folds | Frozen CV manifest |
| Holdout contamination | Protected test dataset |

All learned preprocessing statistics must be fitted
inside the corresponding training fold.

Hyperparameter selection must not use protected
test performance.

## 11. Modelling and Evaluation Strategy

The subsequent modelling stages will compare:

- Dummy classifier.
- Regularised logistic regression.
- Random Forest.
- XGBoost.

Evaluation will consider:

- ROC-AUC.
- Average precision.
- Threshold-dependent classification metrics.
- Probability calibration.
- Brier score and log loss.
- Hypothetical financial costs.
- Subgroup performance and fairness.

Model selection, probability calibration and threshold
selection will use development data only.

The protected test dataset will be reserved for final
evaluation after modelling decisions have been fixed.

## 12. Reproducibility

The feature engineering framework is implemented through:

- src/partition_integrity.py
- src/feature_config.py
- src/feature_engineering.py
- src/preprocessing.py
- src/cross_validation.py

The random state is fixed at 42.

Package versions are recorded in requirements.txt.

Customer-level processed datasets and validation manifests
are excluded from version control.

Aggregate analytical results and integrity metadata
are retained for reproducibility.

## 13. Limitations

- Feature specifications are informed by exploratory
  analysis on the development dataset.
- Strongly correlated predictors may reduce coefficient
  interpretability.
- One-hot encoding may produce additional dimensionality.
- Extreme financial observations remain present.
- Some repayment status categories have undocumented meanings.
- Utilisation is a statement-balance proxy.
- Identical financial profiles may have different outcomes.
- Group-aware partitioning does not guarantee statistical
  independence between all remaining observations.
- Cross-validation results used for model selection may
  produce optimistic performance estimates.
- The dataset represents a historical Taiwanese population
  observed in 2005.
- Independent temporal and external validation are unavailable.

The framework is intended for educational and research
demonstration rather than operational lending decisions.

## 14. Conclusion

The feature engineering and preprocessing framework
provides a reproducible foundation for comparative
credit risk modelling.

All three feature specifications, nine preprocessing
configurations and five cross-validation folds have
passed local execution checks.

Predictive performance, calibration, commercial utility
and subgroup fairness remain to be established.
