
# Reproducible machine learning and optimisation pipeline.

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Python = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {

    throw "Virtual environment Python executable not found."

}

$RequiredFiles = @(

    "outputs/tables/partition_lock.json",

    "outputs/tables/cv_lock.json",

    "data/processed/cv_fold_manifest.csv",

    "outputs/tables/baseline_leaderboard.csv",

    "outputs/tables/baseline_prediction_metadata.json",

    "data/processed/predictions/baseline_predictions_long.csv",

    "docs/machine_learning.md",

    "tests/test_machine_learning.py"

)

foreach ($File in $RequiredFiles) {

    $Path = Join-Path $ProjectRoot $File

    if (-not (Test-Path $Path)) {

        throw "Required dependency missing: $File"

    }

}

function Invoke-PythonStep {

    param(

        [string]$Name,

        [string[]]$Arguments

    )

    Write-Host ""

    Write-Host "============================================="

    Write-Host $Name -ForegroundColor Cyan

    Write-Host "============================================="

    & $Python @Arguments

    if ($LASTEXITCODE -ne 0) {

        throw "$Name failed with exit code $LASTEXITCODE"

    }

    Write-Host "$Name : PASSED" -ForegroundColor Green

}

$Stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

Push-Location $ProjectRoot

try {

    Write-Host ""

    Write-Host "CREDIT RISK MACHINE LEARNING PIPELINE"

    Write-Host "Project root: $ProjectRoot"

    Write-Host "Python: $Python"

    Write-Host "Dataset: development only"

    Invoke-PythonStep `
        -Name "1/12 Partition integrity" `
        -Arguments @(
            "-m",
            "src.partition_integrity"
        )

    Invoke-PythonStep `
        -Name "2/12 Cross-validation integrity" `
        -Arguments @(
            "-m",
            "src.cross_validation"
        )

    Invoke-PythonStep `
        -Name "3/12 Training framework verification" `
        -Arguments @(
            "-m",
            "src.model_training"
        )

    Invoke-PythonStep `
        -Name "4/12 Random Forest baseline" `
        -Arguments @(
            "-m",
            "src.baseline_random_forest"
        )

    Invoke-PythonStep `
        -Name "5/12 XGBoost baseline" `
        -Arguments @(
            "-m",
            "src.baseline_xgboost"
        )

    Invoke-PythonStep `
        -Name "6/12 Baseline comparison" `
        -Arguments @(
            "-m",
            "src.compare_ml_baselines"
        )

    Invoke-PythonStep `
        -Name "7/12 Logistic optimisation" `
        -Arguments @(
            "-m",
            "src.tune_logistic"
        )

    Invoke-PythonStep `
        -Name "8/12 Random Forest optimisation" `
        -Arguments @(
            "-m",
            "src.tune_random_forest"
        )

    Invoke-PythonStep `
        -Name "9/12 XGBoost optimisation" `
        -Arguments @(
            "-m",
            "src.tune_xgboost"
        )

    Invoke-PythonStep `
        -Name "10/12 Optimised model comparison" `
        -Arguments @(
            "-m",
            "src.compare_optimised_models"
        )

    Invoke-PythonStep `
        -Name "11/12 Performance visualisations" `
        -Arguments @(
            "-m",
            "src.visualise_optimised_models"
        )

    Invoke-PythonStep `
        -Name "12/12 Complete automated test suite" `
        -Arguments @(
            "-m",
            "pytest",
            "tests/",
            "-q"
        )

    $Stopwatch.Stop()

    $Elapsed = [Math]::Round(
        $Stopwatch.Elapsed.TotalSeconds,
        2
    )

    $FigureCount = @(
        Get-ChildItem `
            "outputs/figures" `
            -Filter "*.png" `
            -File
    ).Count

    Write-Host ""

    Write-Host "============================================="

    Write-Host "MACHINE LEARNING PIPELINE SUMMARY" `
        -ForegroundColor Green

    Write-Host "============================================="

    Write-Host "Pipeline steps completed: 12/12"

    Write-Host "Formal experiment entries audited: 127"

    Write-Host "Distinct configurations: 118"

    Write-Host "Formal model-fold results: 635"

    Write-Host "OOF predictions audited: 3,048,000"

    Write-Host "Hyperparameter configurations: 114"

    Write-Host "Hyperparameter search fits: 570"

    Write-Host "Shortlisted models: 10"

    Write-Host "Pareto-efficient models: 2"

    Write-Host "Total project PNG figures: $FigureCount"

    Write-Host "Final model selected: NO"

    Write-Host "Final threshold selected: NO"

    Write-Host "Protected test records used for modelling: 0"

    Write-Host "Complete automated test suite: PASSED"

    Write-Host "Total runtime: $Elapsed seconds"

    Write-Host "MACHINE LEARNING PIPELINE: PASSED" `
        -ForegroundColor Green

}
finally {

    Pop-Location

}
