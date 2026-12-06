
# Reproduction Guide

## Environment

- Python 3.12.6
- Windows PowerShell
- Dependencies pinned in requirements.txt

## Installation

Clone the repository:

    git clone https://github.com/Declwa/credit-risk-ml.git
    cd credit-risk-ml

Create and activate a virtual environment:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Reproduction Workflow

Use a separate local copy for full reproduction.

Archive existing generated outputs before reproducing the
project, retaining source code, documentation, tests and
directory placeholders.

Follow the analytical module execution order defined in:

    scripts/run_data_pipeline.ps1
    scripts/run_eda_pipeline.ps1
    scripts/run_feature_pipeline.ps1
    scripts/run_baseline_pipeline.ps1
    scripts/run_ml_pipeline.ps1

Execute the individual analytical modules in their specified
order. Defer full test-suite execution until all analytical
artefacts have been generated.

Do not regenerate frozen partitions during modelling.

## Calibration and Final Evaluation

After completing the preceding analytical modules:

    python -m src.calibration_cv
    python -m src.calibration
    python -m src.calibration_training
    python -m src.run_calibration_experiments
    python -m src.select_final_model
    python -m src.evaluate_final_model
    python -m src.explain_model
    python -m src.assess_fairness

The final model and decision threshold are frozen before
protected test evaluation.

Do not overwrite the frozen decision to improve observed
test performance.

## Verification

After generating all required artefacts:

    python -m pytest tests/ -q

Alternatively:

    .\scripts\verify_project.ps1

The original completed environment achieved 377 passing
automated tests.

Complete fresh-clone reproduction has not been independently
verified. Numerical results and runtime measurements may
vary across environments.

## Artefact Management

The following are excluded from version control:

- Raw customer data.
- Processed customer-level data.
- Customer-level predictions.
- Trained model binaries.
- Virtual environments and IDE caches.

Aggregate analytical results, figures and reproducibility
metadata are retained for portfolio presentation.

## Methodological Safeguards

Model selection and threshold optimisation were performed
using development data.

Protected test outcomes were used for final evaluation and
descriptive fairness assessment, not model reselection.

This project is an educational analytical prototype,
not a validated operational lending system.
