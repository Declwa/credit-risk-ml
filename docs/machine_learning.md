
# Machine Learning and Hyperparameter Optimisation

## 1. Executive Summary

This stage evaluates nonlinear machine learning models for
credit card default prediction using a reproducible, group-aware
cross-validation framework.

Three predictive model families were investigated:

- Regularised logistic regression
- Random Forest
- XGBoost

A prior-probability dummy classifier provided the reference
benchmark.

The leading development-stage configuration was expanded,
unweighted XGBoost using the slow-learning boosting profile.

Its principal results were:

| Metric | Result |
|---|---:|
| Mean validation ROC-AUC | 0.785195 |
| Mean average precision | 0.565610 |
| Pooled Brier score | 0.133314 |
| Pooled log loss | 0.425293 |
| Pooled Brier skill score | 22.6056% |
| Mean training ROC-AUC | 0.808467 |
| Mean generalisation gap | 0.023272 |

Reduced XGBoost remains a competitive alternative, offering
similar predictive performance with substantially fewer
engineered input predictors.

All reported results relate exclusively to development data.
Final model selection, probability calibration and independent
test-set evaluation remain outstanding.

## 2. Experimental Design

### 2.1 Dataset

The modelling dataset contains 24,000 development customers,
including 5,308 observed defaults.

The development default prevalence is 22.1167%.

A separate group-aware test partition contains 6,000 customers.
It was excluded from model fitting, hyperparameter optimisation,
calibration analysis and threshold selection during this stage.

The dataset originates from historical Taiwanese credit card
records collected in 2005.

### 2.2 Predictor Specifications

Three financial predictor specifications were evaluated:

| Specification | Input predictors |
|---|---:|
| Raw | 19 |
| Reduced | 16 |
| Expanded | 37 |

Customer identifiers, demographic attributes and target values
were excluded from the primary predictor matrix.

Demographic attributes are retained separately for subsequent
fairness assessment.

Excluding demographic predictors does not guarantee fairness,
because financial predictors may remain associated with
demographic characteristics.

### 2.3 Cross-Validation

All configurations used the same five frozen stratified,
group-aware development validation folds.

Financially identical customer profiles were assigned to the
same partition and validation fold.

Feature engineering, categorical encoding and applicable
numerical transformations were incorporated within model
pipelines.

Learned preprocessing parameters were fitted independently
within each training fold.

The random state was fixed at 42.

Partition and cross-validation metadata were protected using
SHA-256 checksums.

These integrity controls detect unexpected changes but do not
constitute physical access restrictions on the test dataset.

## 3. Reusable Training Framework

The model training framework provides:

- Consistent estimator construction.
- Fold-specific preprocessing and model fitting.
- Training-only class weight calculation.
- Out-of-fold probability generation.
- Positive-class probability validation.
- Customer and validation-fold alignment checks.
- Training and validation performance diagnostics.
- Model-specific complexity diagnostics.
- Fitting and prediction runtime measurements.
- Reproducible configuration metadata.

The framework supports logistic regression, Random Forest
and XGBoost through a common ModelCVResult container.

The implementation is located in:

    src/model_training.py

## 4. Evaluation Metrics

Mean validation ROC-AUC was the primary ranking metric.

Secondary performance criteria included:

- Average precision.
- Brier score.
- Log loss.
- Expected calibration error.
- Balanced accuracy.
- Precision.
- Recall.
- Specificity.
- F1 score.
- Matthews correlation coefficient.

Metrics were calculated independently within each validation
fold and across pooled out-of-fold predictions.

Mean fold metrics and pooled metrics are distinguished
throughout the analysis.

Brier skill score was calculated relative to the
prior-probability dummy classifier:

    Brier skill = 1 - model Brier / dummy Brier

Positive skill indicates lower probability prediction error
than the reference classifier.

Brier score measures overall probability prediction quality
and should not be interpreted as a pure calibration statistic.

## 5. Original Ensemble Baselines

### 5.1 Random Forest

The original Random Forest configurations used 300 trees,
unrestricted depth, Gini impurity and square-root feature
sampling.

| Specification | ROC-AUC | Average precision | Pooled Brier |
|---|---:|---:|---:|
| Raw | 0.758948 | 0.531550 | 0.139674 |
| Reduced | 0.756928 | 0.526208 | 0.141305 |
| Expanded | 0.763173 | 0.537070 | 0.138640 |

Training ROC-AUC approached 1.0 across all specifications.

The expanded baseline exhibited a generalisation gap of
0.236162, indicating substantial overfitting.

### 5.2 XGBoost

The original XGBoost configurations used:

- 300 boosting rounds.
- Maximum depth of 4.
- Learning rate of 0.05.
- Minimum child weight of 1.
- L2 regularisation of 1.
- No positive-class weighting.

| Specification | ROC-AUC | Average precision | Pooled Brier |
|---|---:|---:|---:|
| Raw | 0.777575 | 0.555460 | 0.134999 |
| Reduced | 0.780627 | 0.556708 | 0.134484 |
| Expanded | 0.781060 | 0.558885 | 0.134524 |

The expanded XGBoost baseline achieved the highest baseline
discrimination.

Reduced XGBoost offered similar discrimination with better
pooled Brier score and a smaller generalisation gap.

## 6. Logistic Regression Optimisation

### 6.1 Search Space

An exhaustive grid search investigated:

- Three feature specifications.
- C values of 0.001, 0.01, 0.1, 1 and 10.
- Unweighted and balanced class weighting.
- Fixed L2 regularisation and lbfgs solver.

The experiment evaluated 30 configurations and 150 model fits,
generating 720,000 out-of-fold predictions.

All six C=1 reference configurations were reproduced.

### 6.2 Results

| Specification | Weighting | Best C | ROC-AUC |
|---|---|---:|---:|
| Raw | None | 0.1 | 0.772969 |
| Raw | Balanced | 0.1 | 0.773161 |
| Reduced | None | 0.01 | 0.776782 |
| Reduced | Balanced | 0.1 | 0.777379 |
| Expanded | None | 0.01 | 0.778552 |
| Expanded | Balanced | 0.01 | 0.779146 |

All specification-weighting combinations achieved their
highest observed discrimination at C values below 1.

The largest improvement remained below 0.001 ROC-AUC.

Expanded unweighted logistic regression with C=0.1 achieved
the lowest pooled Brier score of 0.134803.

## 7. Random Forest Optimisation

### 7.1 Search Space

The targeted grid search evaluated:

- Three feature specifications.
- Maximum depths of 4, 8 and 12.
- Minimum leaf sizes of 5 and 20.
- Unweighted and balanced class weighting.

Tree count remained fixed at 300.

The experiment evaluated 36 configurations and 180 model fits,
representing 54,000 individual trees and 864,000 out-of-fold
predictions.

### 7.2 Results

The leading discrimination configuration used:

- Expanded features.
- Balanced class weighting.
- Maximum depth of 8.
- Minimum leaf size of 20.

Its mean validation ROC-AUC was 0.784048.

| Metric | Original expanded | Optimised AUC leader |
|---|---:|---:|
| Training ROC-AUC | 0.999334 | 0.821214 |
| Validation ROC-AUC | 0.763173 | 0.784048 |
| Generalisation gap | 0.236162 | 0.037166 |
| Mean tree depth | 36.6980 | 8.0000 |
| Mean tree leaves | 2794.7407 | 117.2067 |
| Pooled Brier score | 0.138640 | 0.178919 |

The generalisation gap decreased by 84.26%.

This comparison changes both weighting and complexity.

The expanded unweighted model with depth 8 and minimum leaf
size 5 also improved ROC-AUC, average precision, Brier score
and log loss across all five folds relative to its original
unweighted baseline.

This provides additional evidence supporting the benefit of
tree complexity regularisation.

The lowest Random Forest pooled Brier score was 0.133786,
achieved using reduced features, maximum depth 12, minimum
leaf size 20 and no class weighting.

## 8. XGBoost Optimisation

### 8.1 Search Space

Eight structured boosting profiles investigated combinations
of:

- Maximum tree depth.
- Boosting rounds.
- Learning rate.
- Minimum child weight.
- Row subsampling.
- Column subsampling.
- L1 regularisation.
- L2 regularisation.
- Minimum split loss.

Each profile was evaluated across three predictor
specifications and two weighting strategies.

Balanced positive-class weights were calculated independently
from training-fold class frequencies.

The experiment evaluated 48 configurations and 240 model fits,
representing 81,000 boosting rounds and 1,152,000 out-of-fold
predictions.

All three original unweighted references were reproduced.

### 8.2 Leading Configuration

Model identifier:

    xgboost_expanded_unweighted_slow_learning

| Parameter | Value |
|---|---|
| Feature specification | Expanded |
| Class weighting | None |
| max_depth | 3 |
| n_estimators | 500 |
| learning_rate | 0.02 |
| min_child_weight | 5 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_alpha | 0.0 |
| reg_lambda | 5.0 |
| gamma | 0.0 |
| scale_pos_weight | 1.0 |
| random_state | 42 |

The optimised configuration improved discrimination and
probability prediction quality across all five validation
folds relative to the corresponding unweighted baseline.

The generalisation gap decreased from 0.066037 to 0.023272,
representing a reduction of approximately 64.76%.

### 8.3 Weighting Effects

Across 24 matched XGBoost weighting comparisons:

- Balanced weighting reduced ROC-AUC in 22 configurations.
- Balanced weighting worsened Brier score in all 24.
- Balanced weighting increased recall at threshold 0.5
  in all 24.
- Balanced weighting decreased specificity at threshold
  0.5 in all 24.

These findings demonstrate that class weighting may alter
classification behaviour without improving probability
estimation or overall discrimination.

## 9. Comparative Model Performance

| Family | Baseline AUC | Optimised AUC | Improvement |
|---|---:|---:|---:|
| Logistic regression | 0.778606 | 0.779146 | 0.000540 |
| Random Forest | 0.763173 | 0.784048 | 0.020876 |
| XGBoost | 0.781060 | 0.785195 | 0.004135 |

Random Forest achieved the largest improvement following
hyperparameter optimisation.

XGBoost achieved the highest overall observed validation
ROC-AUC and average precision, and the lowest pooled
Brier score.

Differences between leading ensemble configurations remain
small and should not be interpreted as statistically
established superiority.

## 10. Consolidated Experiment Audit

| Experiment | Entries | Model-fold results | OOF predictions |
|---|---:|---:|---:|
| Original baselines | 13 | 65 | 312000 |
| Logistic optimisation | 30 | 150 | 720000 |
| Random Forest optimisation | 36 | 180 | 864000 |
| XGBoost optimisation | 48 | 240 | 1152000 |
| Total | 127 | 635 | 3048000 |

Nine configurations were reproduced during optimisation.

After removing these duplicate reference configurations,
118 distinct configurations remained.

All experiment entries passed customer alignment, validation
coverage and prediction-derived metric reconciliation checks.

No customer-level prediction values were missing.

These audits establish consistency between saved predictions
and reported evaluation metrics. They do not independently
reconstruct every fitted estimator.

## 11. Pareto-Efficient Model Selection

Pareto efficiency was evaluated among unweighted predictive
configurations using four objectives:

1. Maximise mean validation ROC-AUC.
2. Maximise mean average precision.
3. Minimise pooled Brier score.
4. Minimise input predictor count.

Two configurations remained non-dominated.

| Metric | Expanded XGBoost | Reduced XGBoost |
|---|---:|---:|
| Input predictors | 37 | 16 |
| ROC-AUC | 0.785195 | 0.783708 |
| Average precision | 0.565610 | 0.563170 |
| Pooled Brier | 0.133314 | 0.133533 |
| Generalisation gap | 0.023272 | 0.015750 |
| Pooled log loss | 0.425293 | 0.426218 |
| Pooled ECE | 0.007110 | 0.005592 |

The reduced specification contains 56.76% fewer input
predictors than the expanded specification.

Both specifications are retained for probability calibration
and subsequent model selection.

Predictor count represents engineered input dimensionality,
not necessarily the number of source fields required to
calculate the predictors.

## 12. Provisional Candidate Shortlist

U denotes unweighted and B denotes balanced weighting.

| Configuration | ROC-AUC | Pooled Brier |
|---|---:|---:|
| XGBoost expanded slow learning U | 0.785195 | 0.133314 |
| RF expanded depth 8 leaf 20 B | 0.784048 | 0.178919 |
| RF expanded depth 8 leaf 5 U | 0.783724 | 0.133920 |
| XGBoost reduced conservative U | 0.783708 | 0.133533 |
| RF reduced depth 8 leaf 20 U | 0.783387 | 0.133904 |
| RF reduced depth 12 leaf 20 U | 0.782965 | 0.133786 |
| Logistic expanded C=0.01 B | 0.779146 | 0.182881 |
| Logistic expanded C=0.01 U | 0.778552 | 0.135188 |
| Logistic expanded C=0.1 U | 0.778262 | 0.134803 |
| Logistic reduced C=0.1 B | 0.777379 | 0.182051 |

Candidate roles include best discrimination, best unweighted
discrimination, best reduced specification and best probability
quality within each predictive model family.

Twelve selection roles corresponded to ten unique models.

Exact candidate parameters are recorded in:

    outputs/tables/provisional_candidate_manifest.json

No final fitted production model was selected.

## 13. Commercial Classification Trade-Offs

Models were compared at descriptive target recall levels of
40%, 60% and 80%.

| Recall target | Best shortlisted configuration | TP | FP |
|---|---|---:|---:|
| 40% | Reduced XGBoost | 2124 | 1110 |
| 60% | Reduced XGBoost | 3185 | 3211 |
| 80% | Expanded logistic C=0.01 U | 4247 | 7941 |

Reduced XGBoost generated three fewer false positives than
expanded XGBoost at the 60% target recall.

Logistic regression remained competitive at higher recall.

These operating points demonstrate that global ranking metrics
do not determine performance at every commercial threshold.

Thresholds were selected and evaluated using the same pooled
development predictions. They are descriptive and are not
independently validated deployment thresholds.

False-positive customers should not automatically be
interpreted as rejected applicants, because the dataset
concerns existing credit card customers.

Actual commercial implications depend on the intervention,
exposure, costs and operational constraints.

## 14. Performance Visualisations

Twelve machine learning figures were generated at 300 DPI.

### Optimisation and Generalisation

![Family optimisation](../outputs/figures/32_model_family_optimisation.png)

![Logistic sensitivity](../outputs/figures/33_logistic_regularisation_sensitivity.png)

![Random Forest complexity](../outputs/figures/34_random_forest_complexity_sensitivity.png)

![XGBoost profiles](../outputs/figures/35_xgboost_profile_sensitivity.png)

![Generalisation gaps](../outputs/figures/36_optimised_generalisation_gaps.png)

### Model Selection

![Pareto frontier](../outputs/figures/37_model_pareto_frontier.png)

![ROC curves](../outputs/figures/38_shortlist_roc_curves.png)

![Precision-recall curves](../outputs/figures/39_shortlist_precision_recall_curves.png)

### Probability Quality

![Calibration curves](../outputs/figures/40_shortlist_calibration_curves.png)

![Brier skill](../outputs/figures/41_shortlist_brier_skill.png)

### Commercial Evaluation

![Matched recall](../outputs/figures/42_shortlist_matched_recall.png)

![Prediction correlations](../outputs/figures/43_shortlist_prediction_correlations.png)

## 15. Reproducibility

The automated machine learning workflow is defined in:

    scripts/run_ml_pipeline.ps1

The workflow includes:

1. Partition integrity verification.
2. Cross-validation integrity verification.
3. Training framework verification.
4. Random Forest baseline modelling.
5. XGBoost baseline modelling.
6. Consolidated baseline comparison.
7. Logistic regression optimisation.
8. Random Forest optimisation.
9. XGBoost optimisation.
10. Consolidated optimised model comparison.
11. Performance visualisations.
12. Automated regression testing.

The workflow depends on completed Stage 5 baseline outputs.

Customer-level predictions and fitted model binaries remain
excluded from version control.

Output checksums support verification of individual generated
artefacts. Runtime measurements may vary between executions,
so identical performance does not imply byte-identical
experiment exports.

## 16. Limitations

- The dataset represents historical Taiwanese credit card
  customers from 2005.
- Contemporary and external validity remain unestablished.
- No independent temporal validation was possible.
- Hyperparameter searches used the same development folds
  for selection and comparative performance assessment.
- Selected cross-validation estimates may be optimistic.
- Search spaces were deliberately bounded rather than
  exhaustive across all possible hyperparameters.
- Five validation folds provide limited information about
  performance variability.
- Paired fold comparisons are descriptive and do not
  establish statistical significance.
- Class weighting affects probability estimation.
- Demographic exclusion does not guarantee fairness.
- Matched-recall thresholds are not independently validated.
- Brier score reflects overall probability accuracy rather
  than calibration alone.
- The full dataset underwent initial structural inspection
  before the protected partition was established.
- Test file bytes were accessed for checksum verification,
  but test outcomes were not used for model fitting,
  hyperparameter optimisation or threshold selection.

## 17. Conclusion

Systematic regularisation and model complexity control
improved the predictive performance of all three model
families.

Expanded unweighted XGBoost achieved the strongest observed
development discrimination and probability quality.

Reduced XGBoost represents a competitive lower-dimensional
alternative, while logistic regression remains a valuable
interpretable statistical comparator.

The next stage will assess probability calibration,
predefined commercial cost scenarios and decision thresholds
using development-only procedures.

The protected test partition will be evaluated only after
the final model, calibration method and threshold policy
have been frozen.

This project is an educational analytical investigation,
not a validated live credit decision system.
