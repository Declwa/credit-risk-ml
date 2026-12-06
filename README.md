
# Credit Risk Prediction & Explainable Machine Learning

An end-to-end credit risk analytics project combining statistical
modelling, machine learning, probability calibration, explainable
AI and cost-sensitive decision analysis.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-orange)
![Tests](https://img.shields.io/badge/Tests-377%20Passed-brightgreen)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Executive Summary

This project investigates the prediction of next-month credit
card default using 30,000 historical customer records.

Three model families were evaluated: logistic regression,
Random Forest and XGBoost.

Following systematic hyperparameter optimisation and nested
probability calibration experiments, an unweighted XGBoost
model was selected and evaluated on a protected test dataset
of 6,000 customers.

### Key Results

| Metric | Result |
|---|---:|
| Independent test ROC-AUC | 0.7901 |
| Average precision | 0.5580 |
| Brier score | 0.1338 |
| Calibration slope | 0.9959 |
| Default detection rate | 74.92% |
| Illustrative classification cost reduction | 25.73% |
| Automated tests passed | 377 |

The cost reduction is based on hypothetical classification
costs rather than observed financial savings.

## Business Objective

Develop a reproducible credit risk analytics framework that:

- Identifies customers at elevated risk of default.
- Produces reliable probability estimates.
- Balances predictive performance and classification costs.
- Explains individual and aggregate model behaviour.
- Evaluates demographic performance disparities.

## Dataset

The project uses the UCI Default of Credit Card Clients dataset,
containing historical Taiwanese credit card customer records
from 2005.

- 30,000 customers.
- 24,000 development observations.
- 6,000 protected test observations.
- 22.12% overall default prevalence.
- Six months of repayment, billing and payment history.

Source:
[UCI Machine Learning Repository](https://doi.org/10.24432/C55S3H)

Dataset licence: CC BY 4.0.

Customer identifiers and demographic variables were excluded
from the primary predictive feature set.

Demographic information was retained separately for fairness
assessment.

## Analytical Methodology

1. Automated data acquisition and validation.
2. Exploratory data analysis.
3. Financial feature engineering and preprocessing.
4. Group-aware development and test partitioning.
5. Logistic regression baseline modelling.
6. Random Forest and XGBoost optimisation.
7. Nested cross-fitted probability calibration.
8. Cost-sensitive decision threshold selection.
9. Protected test-set evaluation.
10. SHAP explainability and demographic fairness assessment.
11. Automated testing and reproducibility verification.

Financially identical customer profiles were kept together
during partitioning and cross-validation to reduce leakage.

## Machine Learning Experiments

The analytical framework evaluated:

- 118 distinct model configurations.
- Three financial feature specifications.
- 635 formal baseline and optimisation fold evaluations.
- More than 3 million audited development predictions.
- 30 model-calibration combinations.
- 250 nested calibration base-model fits.

### Model Performance

| Model family | Baseline ROC-AUC | Optimised ROC-AUC |
|---|---:|---:|
| Logistic regression | 0.778606 | 0.779146 |
| Random Forest | 0.763173 | 0.784048 |
| XGBoost | 0.781060 | 0.785195 |

Values represent mean development cross-validation ROC-AUC.

![Model optimisation](outputs/figures/32_model_family_optimisation.png)

### Model Selection and Parsimony

The expanded XGBoost configuration achieved the strongest
observed development discrimination and probability quality.

Reduced XGBoost remained competitive using 16 rather than
37 input predictors.

![Pareto frontier](outputs/figures/37_model_pareto_frontier.png)

### Discrimination

![ROC curves](outputs/figures/38_shortlist_roc_curves.png)

## Probability Calibration

Uncalibrated, sigmoid and isotonic probability estimates
were evaluated using nested group-aware cross-fitting.

Calibration substantially improved probability estimates
for class-weighted models.

However, the leading unweighted XGBoost model achieved
nearly identical Brier scores with and without sigmoid
calibration.

The uncalibrated configuration was retained for simplicity.

| Metric | Development | Protected test |
|---|---:|---:|
| ROC-AUC | 0.785195 | 0.790061 |
| Brier score | 0.133314 | 0.133825 |
| Log loss | 0.425293 | 0.424835 |
| Calibration slope | 1.003480 | 0.995933 |

Development ROC-AUC is the mean cross-validation result.
Other development probability metrics are pooled OOF results.

## Commercial Decision Analysis

A hypothetical false-negative to false-positive cost ratio
of 5:1 was used to establish a theoretical probability
threshold of 16.67%.

The decision threshold was frozen before test evaluation.

### Independent Test Results

| Metric | Standard policy | Cost-based policy |
|---|---:|---:|
| Threshold | 50.00% | 16.67% |
| Recall | 38.10% | 74.92% |
| Specificity | 94.39% | 66.14% |
| Precision | 65.89% | 38.61% |
| Defaults detected | 506 | 995 |
| Defaults missed | 822 | 333 |
| False positives | 262 | 1582 |
| Hypothetical cost | 4372 | 3247 |

The cost-sensitive policy:

- Detected 489 additional defaulting customers.
- Reduced missed defaults by 59.49%.
- Reduced hypothetical classification costs by 25.73%.
- Increased false positives by 1320.

These findings illustrate the importance of aligning model
thresholds with commercial objectives and customer impact.

## Explainable Machine Learning

SHAP analysis was conducted on a reproducible sample of
2,000 development customers.

The five most influential transformed predictors were:

1. Recent delinquency.
2. Maximum repayment delay.
3. Mean repayment delay.
4. Mean monthly payment.
5. Number of delinquent months.

![SHAP feature importance](outputs/figures/44_shap_feature_importance.png)

![SHAP feature effects](outputs/figures/45_shap_beeswarm.png)

SHAP values explain predictions on the model's log-odds
scale and do not establish causal relationships.

## Fairness Assessment

Model performance was assessed across 16 demographic groups
using the protected test predictions.

Eleven groups met the minimum sample requirements.

| Attribute | True-positive rate gap | False-positive rate gap |
|---|---:|---:|
| Age | 14.12 pp | 9.68 pp |
| Education | 10.89 pp | 7.77 pp |
| Marital status | 2.64 pp | 3.62 pp |
| Sex | 3.33 pp | 3.47 pp |

Age and education demonstrated the largest descriptive
classification disparities.

![Fairness analysis](outputs/figures/46_demographic_fairness.png)

These findings warrant further investigation and do not
constitute formal regulatory fairness certification.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | pandas, NumPy |
| Statistical analysis | SciPy, statsmodels |
| Machine learning | scikit-learn, XGBoost |
| Explainability | SHAP |
| Visualisation | Matplotlib, seaborn |
| Testing | pytest, pytest-cov |
| Model persistence | joblib |
| Automation | PowerShell |
| Version control | Git, GitHub |

## Repository Structure

    credit-risk-ml/
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── docs/
    ├── notebooks/
    ├── outputs/
    │   ├── figures/
    │   ├── models/
    │   └── tables/
    ├── scripts/
    ├── src/
    ├── tests/
    ├── requirements.in
    ├── requirements.txt
    └── README.md

## Reproducibility

Clone the repository:

    git clone https://github.com/Declwa/credit-risk-ml.git
    cd credit-risk-ml

Create and activate a Python 3.12 virtual environment
using Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Raw customer data, processed customer-level predictions and
trained model binaries are excluded from version control.

See [Reproduction Guide](docs/reproducibility.md) for the
complete workflow and artefact verification requirements.

## Testing and Quality Assurance

The completed local project passed all 377 automated tests.

The test suite covers:

- Dataset validation and partition integrity.
- Feature engineering and preprocessing.
- Group-aware cross-validation.
- Model training and probability validation.
- Hyperparameter search configuration.
- Prediction and metric reconciliation.
- Final model serialisation.
- Frozen decision policy integrity.
- Explainability and fairness artefacts.

For a fully reproduced local environment:

    python -m pytest tests/ -q

Tests depend on generated analytical artefacts and are not
expected to pass immediately after a fresh clone.

The project does not claim complete statement or branch
coverage.

## Further Documentation

- [Data source](docs/data_source.md)
- [Data dictionary](docs/data_dictionary.md)
- [Exploratory data analysis](docs/exploratory_data_analysis.md)
- [Feature engineering](docs/feature_engineering.md)
- [Baseline statistical modelling](docs/baseline_modelling.md)
- [Machine learning optimisation](docs/machine_learning.md)
- [Commercial recommendations](docs/commercial_recommendations.md)
- [Reproduction guide](docs/reproducibility.md)

## Limitations

- Historical data collected in Taiwan in 2005.
- No contemporary external or temporal validation.
- Development-stage model-selection optimism.
- Hypothetical classification cost assumptions.
- Descriptive fairness comparisons without formal inference.
- Limited demographic subgroup sample sizes.
- No demonstrated causal effect of proposed interventions.

This is an educational analytical prototype, not a validated
automated lending decision system.

## Author

GitHub: [Declwa](https://github.com/Declwa)

Academic background in health data analytics, machine
learning and clinical optometry, with experience in
statistical research and clinical data analysis.
