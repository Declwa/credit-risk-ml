
# Data Source and Provenance

## Original Dataset

- Title: Default of Credit Card Clients
- Creator: I-Cheng Yeh
- Repository: UCI Machine Learning Repository
- Citation year: 2009
- Dataset ID: 350
- DOI: 10.24432/C55S3H
- Geography: Taiwan
- Observation period: April-September 2005
- Licence: Creative Commons Attribution 4.0 International

Dataset:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Licence:
https://creativecommons.org/licenses/by/4.0/

## Recommended Citation

Yeh, I. (2009). Default of Credit Card Clients [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C55S3H

## Data Acquisition

The original dataset is downloaded automatically from UCI
using src/download_data.py.

The original Excel file is preserved locally at:

data/raw/credit_card_default.xls

The validated analytical dataset is generated at:

data/processed/credit_card_default.csv

Both datasets are excluded from Git version control.

## Verified Dataset Characteristics

| Metric | Value |
|---|---:|
| Original records | 30,000 |
| Processed records | 30,000 |
| Total variables | 25 |
| Potential predictors | 23 |
| Unique customer identifiers | 30,000 |
| Missing values | 0 |
| Duplicate customer identifiers | 0 |
| Non-default customers | 23,364 |
| Default customers | 6,636 |
| Default prevalence | 22.12% |
| Records removed | 0 |
| Critical validation checks passed | 16 |

## Raw Data Quality Audit

| Observation | Count |
|---|---:|
| Undocumented education codes | 345 |
| Undocumented marriage codes | 54 |
| Customers with negative bill amounts | 1,930 |
| Negative bill amount observations | 3,932 |
| Customers with repayment code -2 | 6,561 |
| Customers with repayment code 0 | 21,173 |
| Customers with bills exceeding credit limits | 3,931 |
| Duplicate rows excluding customer ID | 35 |

Counts may overlap and should not be summed.

Duplicate rows excluding customer ID do not necessarily
represent duplicate individuals.

## Preprocessing Decisions

1. Standardise variable names.
2. Consolidate education codes 0, 5 and 6 into category 0.
3. Preserve unknown marital status codes.
4. Preserve undocumented repayment status categories.
5. Retain negative statement balances.
6. Retain balances exceeding credit limits.
7. Preserve customer identifiers for traceability.
8. Preserve all records and original target values.
9. Verify integrity through CSV round-trip validation.
10. Investigate identical predictor profiles before splitting.

No statistical scaling, imputation or resampling is
performed during initial dataset preparation.

Any learned transformations will be fitted using training
data only.

## Analytical Limitations

- The dataset represents a historical Taiwanese population.
- Contemporary financial behaviour may differ substantially.
- External validity across countries and financial
  institutions is not established.
- Independent temporal validation is unavailable.
- Some categorical codes are incompletely documented.
- The precise operational definition of default is limited
  by the available source documentation.
- The dataset does not contain verified financial loss,
  intervention cost or recovery information.
- Predictive associations do not establish causation.
- Excluding demographic attributes does not guarantee
  demographic fairness.

## Responsible Use

This project is an educational and research-oriented
machine learning demonstration.

The resulting models are not validated for live lending,
credit approval or automated financial decision-making.

## Attribution and Modifications

The source dataset is distributed under CC BY 4.0.

This project modifies the original dataset through column
renaming, categorical standardisation and format conversion.

Credit remains with the original dataset creator and
the UCI Machine Learning Repository.
