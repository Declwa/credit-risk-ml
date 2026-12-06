
# Baseline Statistical Modelling

## 1. Executive Summary

Baseline statistical modelling was conducted to establish
reproducible performance benchmarks for credit card default
prediction.

Seven model configurations were evaluated:

- Prior-probability dummy classifier.
- Raw logistic regression, unweighted and balanced.
- Reduced logistic regression, unweighted and balanced.
- Expanded logistic regression, unweighted and balanced.

The evaluation used 24,000 development observations and
five frozen stratified group cross-validation folds.

The highest mean ROC-AUC was 0.778606, achieved by
expanded balanced logistic regression.

However, unweighted logistic regression demonstrated
substantially better probability quality.

The reduced unweighted specification achieved competitive
discrimination with considerably fewer encoded predictors,
making it an attractive parsimonious candidate.

The protected 6,000-observation test dataset was not used
for baseline model training or performance evaluation.

## 2. Evaluation Methodology

### 2.1 Cross-Validation

All baseline configurations used identical frozen
StratifiedGroupKFold validation assignments.

| Parameter | Value |
|---|---|
| Development observations | 24,000 |
| Development defaults | 5,308 |
| Default prevalence | 22.1167% |
| Validation folds | 5 |
| Random state | 42 |
| Financial profile overlap | 0 |
| Validation coverage | 100% |

Identical financial profiles were assigned to the same
validation fold.

Feature engineering, categorical encoding and learned
preprocessing transformations were implemented within
the model pipelines.

All learned preprocessing parameters were fitted using
the corresponding training fold only.

### 2.2 Evaluation Metrics

The primary model-selection metric was mean fold ROC-AUC.

Complementary metrics included:

- Average precision.
- Accuracy.
- Balanced accuracy.
- Precision.
- Recall.
- Specificity.
- F1 score.
- Matthews correlation coefficient.
- Brier score.
- Log loss.
- Expected calibration error.
- Brier skill score.

The reference classification threshold was 0.5.

This threshold was not optimised for commercial decisions.

Mean fold metrics and pooled out-of-fold metrics were
reported separately.

Fold standard deviations describe observed performance
variability and are not independent-sample confidence
intervals.

Expected calibration error was calculated using ten
equal-width probability bins.

## 3. Dummy Classifier

The dummy classifier used the prior strategy.

Each model estimated default prevalence from its training
fold and assigned the same probability to every observation
in the corresponding validation fold.

### 3.1 Verified Performance

| Metric | Mean fold result |
|---|---:|
| ROC-AUC | 0.500000 |
| Average precision | 0.221166 |
| Accuracy | 0.778834 |
| Balanced accuracy | 0.500000 |
| Recall | 0.000000 |
| Specificity | 1.000000 |
| F1 score | 0.000000 |
| MCC | 0.000000 |
| Brier score | 0.172252 |
| Log loss | 0.528380 |

### 3.2 Pooled Classification Outcomes

| Outcome | Customers |
|---|---:|
| True negatives | 18,692 |
| False positives | 0 |
| False negatives | 5,308 |
| True positives | 0 |

The dummy classifier achieved approximately 77.88% accuracy
while failing to identify any defaults at threshold 0.5.

This demonstrates why accuracy alone is insufficient
for credit risk model evaluation.

The pooled ROC-AUC was 0.499396 because training prevalence
varied slightly between validation folds.

This does not represent genuine discriminatory ability.

## 4. Regularised Logistic Regression

### 4.1 Model Configuration

| Parameter | Configuration |
|---|---|
| Estimator | LogisticRegression |
| Regularisation | L2 |
| Regularisation parameter C | 1.0 |
| Solver | lbfgs |
| Maximum iterations | 3,000 |
| Feature specifications | Raw, reduced, expanded |
| Class weighting | None or balanced |
| Reference threshold | 0.5 |

The regularisation parameter remained fixed throughout
baseline feature and weighting comparisons.

Hyperparameter optimisation is reserved for a subsequent
modelling stage.

### 4.2 Raw Logistic Regression

The raw unweighted logistic regression model used the
original 19 financial predictors.

| Metric | Mean fold result |
|---|---:|
| ROC-AUC | 0.772520 |
| Average precision | 0.550250 |
| Accuracy | 0.820712 |
| Balanced accuracy | 0.653960 |
| Precision | 0.681992 |
| Recall | 0.354943 |
| Specificity | 0.952976 |
| F1 score | 0.466856 |
| MCC | 0.400429 |
| Brier score | 0.135535 |
| Log loss | 0.433560 |

Mean ROC-AUC improved by 0.272520 relative to
the dummy classifier.

Mean Brier score decreased by approximately 21.3%.

Mean log loss decreased by approximately 17.9%.

The model identified 1,884 defaults while incorrectly
flagging 879 non-defaulting customers.

However, 3,424 defaults remained undetected at
the reference threshold.

### 4.3 Convergence

All five raw logistic regression models converged.

Iteration counts ranged from 107 to 146,
below the maximum of 3,000 iterations.

Encoded feature counts varied between 76 and 77
because some rare repayment categories were absent
from individual training folds.

### 4.4 Coefficient Interpretation

Recent repayment status categories were prominent
among the largest regularised coefficients.

September repayment codes 0, 2 and 3 exhibited
consistent coefficient signs across all five folds.

These findings were broadly consistent with exploratory
evidence concerning recent repayment behaviour.

Coefficients should not be interpreted as causal effects.

Full one-hot encoding, correlated predictors,
regularisation, rare categories and fold-specific scaling
limit direct coefficient comparisons.

## 5. Feature Specification Comparison

Three unweighted feature configurations were compared
with identical modelling parameters.

| Metric | Raw | Reduced | Expanded |
|---|---:|---:|---:|
| Input features | 19 | 16 | 37 |
| Mean encoded features | 76.6 | 35.8 | 94.6 |
| ROC-AUC | 0.772520 | 0.776260 | 0.777658 |
| Average precision | 0.550250 | 0.550480 | 0.549874 |
| Accuracy | 0.820712 | 0.821003 | 0.820419 |
| Recall | 0.354943 | 0.361900 | 0.357754 |
| F1 | 0.466856 | 0.472093 | 0.468427 |
| MCC | 0.400429 | 0.403239 | 0.400282 |
| Brier score | 0.135535 | 0.134943 | 0.134945 |
| Log loss | 0.433560 | 0.431472 | 0.430979 |

The expanded specification achieved the highest
mean ROC-AUC among unweighted models.

The reduced specification achieved slightly higher
average precision, recall, F1 and MCC.

The difference in mean ROC-AUC between expanded
and reduced was only 0.001398.

The reduced specification required approximately
62.2% fewer encoded predictors than the expanded
specification.

### 5.1 Paired Fold Comparisons

| Metric | Reduced improved vs raw | Expanded improved vs raw |
|---|---:|---:|
| ROC-AUC | 4/5 | 5/5 |
| Average precision | 2/5 | 1/5 |
| Brier score | 5/5 | 4/5 |
| Log loss | 4/5 | 5/5 |

Engineered financial predictors provided modest
improvements in discrimination and probability quality.

They did not materially improve average precision.

These paired comparisons are descriptive and do not
establish statistical significance.

### 5.2 Computational Performance

| Specification | Mean fitting time (seconds) |
|---|---:|
| Raw | 1.3975 |
| Reduced | 0.6163 |
| Expanded | 2.4634 |

The reduced specification fitted approximately four
times faster than the expanded specification in
the observed execution.

Runtime measurements depend on hardware, system load
and software configuration.

Both reduced and expanded specifications remain
candidates for subsequent optimisation.

## 6. Class Weighting Comparison

Balanced class weighting was investigated to assess
the impact of class imbalance on default detection.

Class weights were calculated independently from
each training fold.

Default observations received approximately 3.52 times
the weight of non-default observations.

### 6.1 Discrimination and Probability Quality

| Specification | Weighting | ROC-AUC | AP | Brier score | Log loss |
|---|---|---:|---:|---:|---:|
| Expanded | Balanced | 0.778606 | 0.545587 | 0.182013 | 0.555126 |
| Expanded | None | 0.777658 | 0.549874 | 0.134945 | 0.430979 |
| Reduced | Balanced | 0.777165 | 0.547976 | 0.181897 | 0.556309 |
| Reduced | None | 0.776260 | 0.550480 | 0.134943 | 0.431472 |
| Raw | Balanced | 0.772978 | 0.549147 | 0.182861 | 0.559112 |
| Raw | None | 0.772520 | 0.550250 | 0.135535 | 0.433560 |

Balanced weighting provided small ROC-AUC improvements
but worsened average precision for every specification.

Brier score and log loss deteriorated across all five
validation folds for every balanced specification.

### 6.2 Threshold-Dependent Classification

| Specification | Weighting | Precision | Recall | Specificity | F1 |
|---|---|---:|---:|---:|---:|
| Expanded | Balanced | 0.470097 | 0.623236 | 0.800503 | 0.535894 |
| Expanded | None | 0.678448 | 0.357754 | 0.951799 | 0.468427 |
| Reduced | Balanced | 0.484359 | 0.607788 | 0.816284 | 0.539014 |
| Reduced | None | 0.679107 | 0.361900 | 0.951372 | 0.472093 |
| Raw | Balanced | 0.473671 | 0.603057 | 0.809705 | 0.530511 |
| Raw | None | 0.681992 | 0.354943 | 0.952976 | 0.466856 |

Balanced weighting increased recall while reducing
specificity and precision at threshold 0.5.

For the expanded specification, balanced weighting
identified 1,409 additional defaults but generated
2,828 additional false positives.

The substantial recall improvement should not be
confused with an equivalent improvement in discrimination.

### 6.3 Probability Calibration

Observed default prevalence was 22.1167%.

| Specification | Weighting | Mean predicted probability | Pooled ECE |
|---|---|---:|---:|
| Raw | None | 0.221153 | 0.009264 |
| Reduced | None | 0.221052 | 0.008547 |
| Expanded | None | 0.221056 | 0.006216 |
| Raw | Balanced | 0.434502 | 0.213385 |
| Reduced | Balanced | 0.433115 | 0.211949 |
| Expanded | Balanced | 0.431459 | 0.210299 |

Balanced models substantially overestimated the
observed default prevalence.

Unweighted models demonstrated considerably better
calibration under the evaluated probability metrics.

Additional calibration assessment is required before
interpreting model outputs as reliable individual
probabilities of default.

## 7. Consolidated Baseline Leaderboard

| Rank | Model | Mean ROC-AUC | Mean AP | Pooled Brier skill |
|---:|---|---:|---:|---:|
| 1 | Expanded balanced | 0.778606 | 0.545587 | -5.67% |
| 2 | Expanded unweighted | 0.777658 | 0.549874 | 21.66% |
| 3 | Reduced balanced | 0.777165 | 0.547976 | -5.60% |
| 4 | Reduced unweighted | 0.776260 | 0.550480 | 21.66% |
| 5 | Raw balanced | 0.772978 | 0.549147 | -6.16% |
| 6 | Raw unweighted | 0.772520 | 0.550250 | 21.31% |
| 7 | Dummy prior | 0.500000 | 0.221166 | 0.00% |

Ranking is based on mean fold ROC-AUC.

Brier skill score is calculated relative to the
pooled out-of-fold dummy probability benchmark:

BSS = 1 - (model Brier score / dummy Brier score)

All unweighted logistic models improved probability
quality relative to the dummy classifier.

All balanced models performed worse than the dummy
classifier under this probability-quality measure
before calibration.

## 8. Prediction Correlations

Spearman correlations were calculated across aligned
out-of-fold probability predictions.

| Specification | Weighted versus unweighted |
|---|---:|
| Raw | 0.9979 |
| Reduced | 0.9966 |
| Expanded | 0.9967 |

These high correlations indicate that weighting
produced relatively small changes in risk rankings.

The principal observed impact was on the probability
scale and threshold-dependent classification behaviour.

Subsequent analysis should compare weighted models
with unweighted models at equivalent sensitivity
or false-positive rates.

## 9. Prediction Integrity

All seven configurations were consolidated into
long-format and wide-format prediction datasets.

| Integrity measure | Result |
|---|---|
| Unique customers | 24,000 |
| Model configurations | 7 |
| Total predictions | 168,000 |
| Model-fold results | 35 |
| Long-format dimensions | 168,000 x 7 |
| Wide-format dimensions | 24,000 x 11 |
| Missing predictions | 0 |
| Duplicate customer-model pairs | 0 |
| Validation coverage | 100% |
| Stored metric reconciliation | Passed |
| Prediction alignment | Passed |

Prediction files were aligned using customer identifiers,
observed outcomes, financial profile groups and frozen
validation fold assignments.

SHA-256 checksums were recorded in:

`outputs/tables/baseline_prediction_metadata.json`

Customer-level predictions remain excluded from
version control.

## 10. Performance Visualisations

Ten baseline modelling figures were exported at 300 DPI.

### Discrimination

![ROC curves](../outputs/figures/22_baseline_roc_curves.png)

![Precision-recall curves](../outputs/figures/23_baseline_precision_recall_curves.png)

![Discrimination comparison](../outputs/figures/25_baseline_discrimination.png)

### Probability Quality

![Calibration comparison](../outputs/figures/24_baseline_calibration.png)

![Brier skill scores](../outputs/figures/28_baseline_brier_skill.png)

### Classification Performance

![Confusion matrices](../outputs/figures/26_baseline_confusion_matrices.png)

![Classification metrics](../outputs/figures/27_baseline_classification_metrics.png)

![Threshold sensitivity](../outputs/figures/29_baseline_threshold_sensitivity.png)

### Prediction Structure

![Prediction correlations](../outputs/figures/30_baseline_prediction_correlations.png)

![Probability distributions](../outputs/figures/31_baseline_probability_distributions.png)

ROC curves and precision-recall curves use pooled
out-of-fold predictions.

Discrimination comparison error bars represent
one fold standard deviation.

The figure inventory records filenames, file sizes,
SHA-256 checksums and export resolution.

## 11. Commercial Interpretation

The baseline results demonstrate meaningful
improvement over prevalence-only prediction.

However, identifying more defaults at a fixed threshold
does not necessarily improve commercial utility.

False negatives and false positives may generate
different financial consequences.

Subsequent commercial evaluation will incorporate:

- Hypothetical misclassification cost scenarios.
- Alternative decision thresholds.
- Probability calibration.
- Sensitivity and specificity trade-offs.
- Risk ranking and customer prioritisation.
- Subgroup performance and fairness assessment.

No realised financial savings or operational lending
outcomes have been established.

## 12. Provisional Model Selection

The expanded balanced specification remains the
formal baseline discrimination leader.

The expanded unweighted specification remains
a strong probability-quality candidate.

The reduced unweighted specification offers competitive
performance with substantially fewer predictors.

Reduced balanced logistic regression achieved the
highest baseline F1 score and balanced accuracy
at threshold 0.5.

No final model has been selected.

Random Forest, XGBoost and regularisation optimisation
will be considered in subsequent experiments.

Final model selection must account for discrimination,
probability quality, model complexity, calibration
and commercial utility.

## 13. Limitations

- Baseline specifications were informed by development
  dataset exploratory analysis.
- The same development folds were used for model
  comparison and provisional ranking.
- Model selection may introduce optimistic estimates.
- Fold standard deviations are not independent-sample
  confidence intervals.
- Class weighting changes probability interpretation.
- Small metric differences do not establish
  statistical significance.
- Probability calibration has not yet been optimised.
- Decision thresholds have not been selected using
  commercial costs.
- Financial predictors may act as demographic proxies.
- The dataset represents a historical Taiwanese
  population observed in 2005.
- External and temporal validation are unavailable.

This project is intended for educational and research
demonstration rather than operational lending decisions.

## 14. Reproducibility

The baseline modelling framework consists of:

- src/evaluation.py
- src/baseline_dummy.py
- src/baseline_logistic.py
- src/compare_features.py
- src/compare_class_weights.py
- src/consolidate_predictions.py
- src/visualise_baselines.py

The modelling framework reuses frozen dataset partitions,
frozen validation assignments and reusable preprocessing
pipelines.

Aggregate results, analytical figures and reproducibility
metadata are retained for version control.

Customer-level prediction datasets are excluded.

## 15. Conclusion

Baseline statistical modelling established a robust
reference for subsequent machine learning comparisons.

Logistic regression demonstrated meaningful discriminatory
and probabilistic improvement over the dummy classifier.

Feature engineering provided modest additional
discriminatory improvements.

Class weighting improved default detection at threshold 0.5
but substantially deteriorated uncalibrated probability
quality.

These results provide the foundation for subsequent
machine learning optimisation, calibration, interpretability,
fairness analysis and commercial evaluation.
