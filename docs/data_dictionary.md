
# Data Dictionary

## Dataset Overview

The analytical dataset contains 30,000 credit card customer
records and 25 variables, comprising 23 potential predictors,
one customer identifier and one binary outcome.

Financial amounts are denominated in New Taiwan Dollars (NTD).
The observation period is April to September 2005.

## Customer Characteristics

| Variable | Original Variable | Type | Description |
|---|---|---|---|
| customer_id | ID | Integer | Unique customer identifier |
| credit_limit | LIMIT_BAL | Integer | Granted credit limit (NTD) |
| sex | SEX | Categorical | Recorded sex |
| education | EDUCATION | Categorical | Education category |
| marriage | MARRIAGE | Categorical | Marital status |
| age | AGE | Integer | Customer age in years |

## Repayment History

| Variable | Original Variable | Description |
|---|---|---|
| repayment_status_sep | PAY_0 | September repayment status |
| repayment_status_aug | PAY_2 | August repayment status |
| repayment_status_jul | PAY_3 | July repayment status |
| repayment_status_jun | PAY_4 | June repayment status |
| repayment_status_may | PAY_5 | May repayment status |
| repayment_status_apr | PAY_6 | April repayment status |

## Monthly Bill Amounts

All variables are integers denominated in NTD.

| Variable | Original Variable | Description |
|---|---|---|
| bill_amount_sep | BILL_AMT1 | September statement balance |
| bill_amount_aug | BILL_AMT2 | August statement balance |
| bill_amount_jul | BILL_AMT3 | July statement balance |
| bill_amount_jun | BILL_AMT4 | June statement balance |
| bill_amount_may | BILL_AMT5 | May statement balance |
| bill_amount_apr | BILL_AMT6 | April statement balance |

## Monthly Payment Amounts

All variables are integers denominated in NTD.

| Variable | Original Variable | Description |
|---|---|---|
| payment_amount_sep | PAY_AMT1 | September payment amount |
| payment_amount_aug | PAY_AMT2 | August payment amount |
| payment_amount_jul | PAY_AMT3 | July payment amount |
| payment_amount_jun | PAY_AMT4 | June payment amount |
| payment_amount_may | PAY_AMT5 | May payment amount |
| payment_amount_apr | PAY_AMT6 | April payment amount |

## Target Variable

| Variable | Original Variable | Type | Description |
|---|---|---|---|
| default_next_month | default payment next month | Binary | Default in the subsequent month |

- 0: Non-default.
- 1: Default.

## Categorical Encoding

### Sex

| Code | Meaning |
|---|---|
| 1 | Male |
| 2 | Female |

### Education

| Code | Meaning |
|---|---|
| 0 | Unknown or undocumented |
| 1 | Graduate school |
| 2 | University |
| 3 | High school |
| 4 | Other |

Original education codes 0, 5 and 6 are consolidated
into category 0 during preprocessing.

### Marital Status

| Code | Meaning |
|---|---|
| 0 | Unknown or undocumented |
| 1 | Married |
| 2 | Single |
| 3 | Other |

### Repayment Status

| Code | Meaning |
|---|---|
| -2 | Undocumented source category |
| -1 | Payment made on time |
| 0 | Undocumented source category |
| 1-8 | Payment delay in months |
| 9 | Payment delay of nine months or more |

Codes -2 and 0 are retained separately because their
precise meanings are not fully documented by UCI.

Code 9 is documented but does not occur in the observed data.

## Modelling Roles

- customer_id: identifier, excluded from predictive features.
- sex, education, marriage and age: demographic auditing.
- credit_limit: candidate predictor.
- repayment status variables: candidate predictors.
- bill amount variables: candidate predictors.
- payment amount variables: candidate predictors.
- default_next_month: prediction target.

Demographic variables are excluded from the primary
predictive model and retained for fairness assessment.

Any alternative feature specification will be evaluated
and documented separately.

## Source

UCI Machine Learning Repository:
https://doi.org/10.24432/C55S3H
