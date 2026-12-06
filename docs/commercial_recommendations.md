
# Commercial Implications and Recommendations

## Executive Summary

This project developed an explainable credit risk prediction
model using 30,000 historical credit card customer records.

The final XGBoost model achieved a ROC-AUC of 0.7901 on
a protected test dataset of 6,000 customers.

Under an illustrative 5:1 false-negative to false-positive
cost ratio, a predefined decision threshold of 16.67%
reduced hypothetical classification costs by 25.73%
relative to the conventional 50% threshold.

## 1. Commercial Performance

| Metric | Default policy | Cost-based policy |
|---|---:|---:|
| Probability threshold | 50.00% | 16.67% |
| Recall | 38.10% | 74.92% |
| Specificity | 94.39% | 66.14% |
| Precision | 65.89% | 38.61% |
| Defaults detected | 506 | 995 |
| Defaults missed | 822 | 333 |
| False positives | 262 | 1582 |
| Hypothetical cost | 4372 | 3247 |

The cost-based policy:

- Detected 489 additional defaulting customers.
- Reduced missed defaults by 59.49%.
- Reduced hypothetical classification costs by 25.73%.
- Generated 1320 additional false-positive classifications.

The cost assumptions are illustrative and do not represent
actual financial savings.

## 2. Key Predictive Signals

SHAP analysis identified the following leading predictors:

1. Recent delinquency.
2. Maximum repayment delay.
3. Mean repayment delay.
4. Mean monthly payment.
5. Number of delinquent months.

Repayment history is the dominant predictive signal.

The findings support investigating repayment behaviour
and payment patterns within early-warning risk systems.

SHAP values explain model predictions, not causal effects.

![SHAP importance](../outputs/figures/44_shap_feature_importance.png)

## 3. Probability Reliability

The final model achieved:

- Test Brier score: 0.133825.
- Calibration slope: 0.995933.
- Expected calibration error: 0.012113.
- Observed default rate: 22.13%.
- Mean predicted default probability: 22.49%.

Additional calibration provided negligible improvements
for the selected unweighted XGBoost configuration during
development and was therefore omitted.

## 4. Fairness Considerations

Demographic variables were excluded from the primary
predictor matrix and retained separately for auditing.

| Attribute | TPR gap | FPR gap |
|---|---:|---:|
| Age | 14.12 pp | 9.68 pp |
| Education | 10.89 pp | 7.77 pp |
| Marital status | 2.64 pp | 3.62 pp |
| Sex | 3.33 pp | 3.47 pp |

Age and education demonstrated the largest descriptive
classification disparities.

Five demographic groups did not meet minimum sample
requirements for comparative reporting.

Demographic exclusion does not guarantee fairness.
Financial predictors may remain associated with
demographic characteristics.

![Fairness assessment](../outputs/figures/46_demographic_fairness.png)

## 5. Recommendations

### Early-warning risk assessment

Investigate model-assisted identification of customers
experiencing repayment difficulties.

Potential applications include supportive customer
outreach and prioritisation of manual account reviews.

### Cost-sensitive decisions

Establish actual intervention costs, credit exposures
and expected benefits before selecting operational
decision thresholds.

Consider customer harm, intervention capacity and
false-positive consequences alongside financial costs.

### Model monitoring

Monitor discrimination, probability calibration,
default prevalence and predictor distribution changes.

### Fairness and governance

Investigate demographic performance disparities using
representative contemporary data and uncertainty estimates.

Retain appropriate human oversight and independent
model validation.

### External validation

Evaluate the model on more recent and representative
customer populations before considering operational use.

## 6. Limitations

- Historical Taiwanese credit card data from 2005.
- No independent temporal or external validation.
- Hypothetical rather than observed intervention costs.
- Development-stage hyperparameter selection optimism.
- Descriptive fairness assessment without formal inference.
- Limited subgroup sample sizes.
- SHAP attribution does not establish causality.
- No evidence that proposed interventions reduce defaults.

## Conclusion

The project demonstrates how predictive modelling,
probability calibration, explainable machine learning
and cost-sensitive evaluation can support credit risk
analytics.

The final model is an educational analytical prototype,
not a validated automated lending decision system.
