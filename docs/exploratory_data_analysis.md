
# Exploratory Data Analysis

## 1. Executive Summary

This exploratory analysis investigates historical credit card
repayment behaviour, financial characteristics and demographic
outcome disparities associated with subsequent default.

All outcome-driven analyses were restricted to the development
dataset of 24,000 customers.

The principal findings were:

- Historical repayment behaviour demonstrated the strongest
  univariate associations with subsequent default.
- Persistent delinquency was associated with substantially
  elevated observed default prevalence.
- Credit limits exhibited an inverse association with default.
- Credit utilisation demonstrated a non-linear relationship
  with default risk.
- Zero-payment frequency provided additional information
  regarding historical financial behaviour.
- Several candidate predictors exhibited substantial redundancy.
- Observed demographic disparities support subsequent
  model fairness assessment.

These findings inform candidate feature development rather
than establish causal relationships or final model performance.

## 2. Dataset Partitioning and Leakage Prevention

The original dataset contains 30,000 customers.

The analytical dataset was partitioned using
StratifiedGroupKFold with five folds and random state 42.

Identical financial predictor profiles were assigned to
the same partition.

| Metric | Result |
|---|---:|
| Original records | 30,000 |
| Development records | 24,000 |
| Protected test records | 6,000 |
| Primary financial predictors | 19 |
| Unique financial profiles | 29,183 |
| Repeated financial profiles | 134 |
| Customers in repeated profiles | 951 |
| Profiles with conflicting outcomes | 85 |
| Customer identifier overlap | 0 |
| Financial profile overlap | 0 |
| Records removed | 0 |

The development dataset contained 5,308 default cases and
18,692 non-default cases.

Development default prevalence was 22.1167%.

The protected test dataset is reserved for final model
evaluation. Initial full-dataset structural inspection
preceded partitioning, so the holdout is not completely
unseen in the strictest research sense.

All subsequent outcome-driven exploratory analyses used
the development dataset exclusively.

## 3. Descriptive Statistics

### 3.1 Target Distribution

| Outcome | Customers | Percentage |
|---|---:|---:|
| Non-default | 18,692 | 77.88% |
| Default | 5,308 | 22.12% |

![Target distribution](../outputs/figures/01_target_distribution.png)

The observed class imbalance supports evaluation using
precision-recall metrics, discrimination, calibration
and threshold-dependent performance rather than accuracy alone.

### 3.2 Credit Limits

| Statistic | Non-default | Default |
|---|---:|---:|
| Mean credit limit (NTD) | 177,520.97 | 130,025.94 |
| Median credit limit (NTD) | 150,000 | 90,000 |

The default group had a 26.75% lower mean credit limit
and a 40% lower median credit limit.

![Credit limit distribution](../outputs/figures/02_credit_limit_distribution.png)

### 3.3 Financial Distribution Characteristics

Monthly bill amounts exhibited positive skewness,
approximately ranging from 2.68 to 3.17.

Monthly payment amounts exhibited substantially greater
positive skewness, ranging from approximately 10.62 to 31.72.

These findings support evaluating logarithmic transformations
and robust scaling within the modelling pipeline.

Negative bill amounts and extreme financial observations
were retained.

## 4. Credit Limits and Utilisation

### 4.1 Credit Limit Bands

| Credit limit (NTD) | Customers | Default rate |
|---|---:|---:|
| Up to 50,000 | 6,097 | 31.97% |
| Above 50,000 to 100,000 | 3,862 | 25.79% |
| Above 100,000 to 200,000 | 6,395 | 19.23% |
| Above 200,000 to 300,000 | 4,077 | 16.31% |
| Above 300,000 to 500,000 | 3,397 | 13.25% |
| Above 500,000 | 172 | 10.47% |

Observed default prevalence decreased consistently across
increasing credit limit bands.

Customers in the lowest band experienced approximately
3.05 times the observed default prevalence of customers
in the highest band.

The highest band contained relatively few observations,
resulting in greater statistical uncertainty.

![Default by credit limit](../outputs/figures/03_default_by_credit_limit.png)

### 4.2 Credit Utilisation

Credit utilisation was calculated as monthly statement
balance divided by granted credit limit.

This measure is a statement-balance-to-credit-limit proxy,
rather than a verified operational utilisation measure.

| Six-month mean utilisation | Customers | Default rate |
|---|---:|---:|
| Non-positive | 832 | 34.38% |
| Above 0% to 25% | 10,704 | 16.53% |
| Above 25% to 50% | 3,599 | 20.06% |
| Above 50% to 75% | 3,907 | 25.57% |
| Above 75% to 100% | 4,446 | 30.48% |
| Above 100% | 512 | 34.57% |

The relationship between utilisation and default was
non-linear, with elevated observed default prevalence
among customers with non-positive and very high utilisation.

![Mean utilisation](../outputs/figures/05_default_by_mean_utilisation.png)

Median six-month mean utilisation was 23.79% in the
non-default group and 46.57% in the default group.

These findings support evaluating utilisation ratios,
non-positive utilisation indicators and over-limit indicators.

## 5. Repayment Behaviour

### 5.1 Recent Repayment Status

| September repayment status | Default rate |
|---|---:|
| -2 | 13.13% |
| -1 | 16.64% |
| 0 | 12.82% |
| 1 | 34.47% |
| 2 | 69.32% |
| 3 | 76.86% |

Recent repayment delays demonstrated substantial
associations with subsequent default.

Rare repayment categories produced less stable estimates.

Undocumented repayment codes -2 and 0 were preserved
as separate source categories.

![Recent repayment status](../outputs/figures/07_default_by_repayment_status.png)

### 5.2 Delinquency Frequency

Delinquency was defined as a positive repayment delay code.

| Delinquent months | Customers | Default rate |
|---|---:|---:|
| 0 | 15,998 | 11.73% |
| 1 | 3,470 | 29.68% |
| 2 | 1,534 | 38.66% |
| 3 | 915 | 51.69% |
| 4 | 775 | 57.29% |
| 5 | 240 | 56.25% |
| 6 | 1,068 | 70.79% |

Customers with six delinquent months experienced
approximately 6.03 times the observed default prevalence
of customers with no positive repayment delay codes.

![Delinquency frequency](../outputs/figures/08_default_by_delinquent_months.png)

### 5.3 Repayment Persistence

Customers who subsequently defaulted experienced an average
of 2.0011 delinquent months, compared with 0.5012 months
among non-default customers.

Mean consecutive recent delinquency was 1.6453 months
among default customers and 0.3236 months among
non-default customers.

These findings support evaluating repayment recency,
frequency, severity and persistence.

### 5.4 Utilisation and Delinquency

| Mean utilisation | Historical delinquency | Default rate |
|---|---|---:|
| Positive | No | 11.29% |
| Positive | Yes | 43.24% |
| Non-positive | No | 30.94% |
| Non-positive | Yes | 37.02% |

Elevated default prevalence among customers with
non-positive utilisation persisted in the absence of
positive repayment delay codes.

This pattern motivates exploratory interaction features
but does not establish a formal statistical interaction.

## 6. Financial Behaviour and Correlations

### 6.1 Univariate Associations

| Predictor | Spearman correlation |
|---|---:|
| Mean repayment delay | 0.3913 |
| Delinquent months | 0.3888 |
| Recent consecutive delinquency | 0.3870 |
| Maximum repayment delay | 0.3733 |
| September repayment status | 0.2947 |
| August repayment status | 0.2217 |
| Zero-payment months | 0.1971 |
| Mean monthly payment | -0.1754 |
| Credit limit | -0.1692 |

Aggregated repayment characteristics demonstrated stronger
univariate correlations than individual monthly repayment
status variables.

Correlation coefficients do not establish independent
predictive importance.

![Target correlations](../outputs/figures/14_target_correlations.png)

### 6.2 Predictor Redundancy

Nineteen predictor pairs exhibited absolute Spearman
correlations of at least 0.85.

| Predictor pair | Correlation |
|---|---:|
| Mean monthly payment / total payments | 1.0000 |
| Delinquent months / mean repayment delay | 0.9980 |
| Maximum / mean repayment delay | 0.9882 |
| Delinquent months / maximum repayment delay | 0.9818 |
| Mean / maximum utilisation | 0.9544 |
| September / August bill amount | 0.9109 |

Exact mathematical redundancy will be avoided.

Reduced and expanded feature specifications will be
evaluated during model development.

![Spearman correlations](../outputs/figures/13_spearman_correlations.png)

### 6.3 Zero-Payment Behaviour

Customers with no zero-payment months experienced
a default prevalence of 13.94%.

Customers with six zero-payment months experienced
a default prevalence of 38.15%.

The observed rate ratio was approximately 2.74.

Zero payments do not necessarily indicate missed
repayments and should be interpreted alongside
other financial characteristics.

![Zero-payment frequency](../outputs/figures/16_zero_payment_risk.png)

## 7. Demographic and Fairness Exploration

### 7.1 Observed Outcomes by Recorded Sex

| Recorded sex | Customers | Default rate |
|---|---:|---:|
| Female | 14,527 | 20.93% |
| Male | 9,473 | 23.93% |

The observed absolute disparity was approximately
3.00 percentage points.

![Default by recorded sex](../outputs/figures/17_default_by_sex.png)

### 7.2 Age Groups

| Age group | Customers | Default rate |
|---|---:|---:|
| 18-29 | 7,640 | 22.80% |
| 30-39 | 9,038 | 20.25% |
| 40-49 | 5,187 | 22.96% |
| 50-59 | 1,865 | 25.04% |
| 60+ | 270 | 28.89% |

The lowest observed default prevalence occurred in
the 30-39 age group.

The oldest age group exhibited the highest prevalence
but greater uncertainty due to its smaller sample.

![Default by age](../outputs/figures/18_default_by_age.png)

### 7.3 Observed Demographic Disparities

| Attribute | Maximum observed gap (percentage points) |
|---|---:|
| Recorded sex | 3.00 |
| Age group | 8.64 |
| Education | 18.42 |
| Marital status | 7.21 |

These comparisons excluded categories containing
fewer than 100 customers.

The education disparity was partly driven by the
undocumented education category and should not be
interpreted as a substantive educational effect.

### 7.4 Intersectional Analysis

The direction of the observed sex disparity differed
in the oldest age group.

Women aged 60 and above experienced an observed
default prevalence of 32.81%, compared with 25.35%
among men in the same age group.

These subgroups contained only 128 and 142 customers,
respectively.

![Intersectional analysis](../outputs/figures/21_intersectional_default_risk.png)

Observed outcome disparities do not establish
algorithmic discrimination.

Demographic variables will remain available for
subsequent subgroup performance and fairness auditing
but will be excluded from the primary predictive models.

Excluding demographic variables does not guarantee
fairness because financial variables may act as proxies.

## 8. Feature Engineering Recommendations

| Feature family | Candidate predictors |
|---|---|
| Credit exposure | Credit limit |
| Utilisation | Recent, mean and maximum utilisation |
| Utilisation anomalies | Non-positive and over-limit indicators |
| Repayment recency | September repayment status |
| Repayment frequency | Number of delinquent months |
| Repayment persistence | Consecutive recent delinquency |
| Repayment severity | Mean or maximum repayment delay |
| Payment behaviour | Zero-payment months, mean payment |
| Financial trends | Changes in utilisation and balances |
| Interactions | Utilisation and delinquency |

Candidate features will be evaluated through group-aware
cross-validation.

The engineered feature specification will be compared
against the original 19 financial predictors.

Any learned scaling, transformation or feature selection
will occur within the training pipeline.

## 9. Commercial Implications

The findings suggest that historical repayment behaviour
and relative borrowing exposure may provide useful
information for account monitoring and early intervention.

Potential applications include:

- Prioritising accounts for supportive outreach.
- Identifying persistent repayment difficulties.
- Investigating unusual utilisation patterns.
- Allocating limited monitoring resources.
- Assessing model performance across customer subgroups.

These are exploratory applications rather than validated
operational recommendations.

Commercial value will subsequently be evaluated using
explicit hypothetical cost assumptions and calibrated
model predictions.

## 10. Limitations

- The dataset represents a historical Taiwanese population
  observed during 2005.
- The findings may not generalise to contemporary markets.
- Independent temporal and external validation are unavailable.
- Some source repayment and demographic categories are
  incompletely documented.
- Identical financial profiles may have different outcomes.
- Wilson confidence intervals assume independent observations
  and are not adjusted for repeated financial profiles.
- Multiple exploratory comparisons were conducted without
  multiplicity adjustment.
- Credit limit and utilisation bands are analyst-defined.
- The minimum demographic group size is an exploratory
  reporting threshold.
- Correlations do not establish causation or independent
  predictive importance.
- No actual financial loss or intervention cost data exist.
- Observed demographic disparities do not establish
  algorithmic unfairness.

## 11. Reproducibility

The exploratory analysis is implemented through modular
Python scripts:

- src/split_data.py
- src/eda_descriptive.py
- src/eda_credit_utilisation.py
- src/eda_repayment.py
- src/eda_financial.py
- src/eda_demographics.py

All analytical tables are stored in outputs/tables/.

All visualisations are stored in outputs/figures/.

The protected test dataset was excluded from the
outcome-driven exploratory analysis.

## 12. Conclusion

Historical repayment behaviour represents a promising
feature family for subsequent predictive modelling.

Credit exposure, utilisation and payment behaviour
provide complementary candidate information.

Non-linear relationships and predictor redundancy
justify comparing regularised logistic regression
with tree-based machine learning models.

Final predictive performance, probability calibration,
commercial utility and subgroup fairness remain to be
established through subsequent modelling and evaluation.
