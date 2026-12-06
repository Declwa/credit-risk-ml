
# Automated feature engineering verification pipeline.

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Project virtual environment not found."
}

$RequiredFiles = @(
    "outputs/tables/partition_lock.json",
    "outputs/tables/cv_lock.json",
    "data/processed/cv_fold_manifest.csv",
    "docs/feature_engineering.md"
)

foreach ($File in $RequiredFiles) {
    $Path = Join-Path $ProjectRoot $File

    if (-not (Test-Path $Path)) {
        throw "Required file missing: $File"
    }
}

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    Write-Host ""
    Write-Host "=== $Name ===" -ForegroundColor Cyan

    & $Python @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Pipeline failed at step: $Name"
    }
}

Push-Location $ProjectRoot

$Timer = [System.Diagnostics.Stopwatch]::StartNew()

try {
    Invoke-PythonStep `
        -Name "1. Frozen partition verification" `
        -Arguments @("-m", "src.partition_integrity")

    Invoke-PythonStep `
        -Name "2. Feature configuration" `
        -Arguments @("-m", "src.feature_config")

    Invoke-PythonStep `
        -Name "3. Feature engineering" `
        -Arguments @("-m", "src.feature_engineering")

    Invoke-PythonStep `
        -Name "4. Model preprocessing" `
        -Arguments @("-m", "src.preprocessing")

    Invoke-PythonStep `
        -Name "5. Frozen cross-validation verification" `
        -Arguments @("-m", "src.cross_validation")

    Invoke-PythonStep `
        -Name "6. Complete automated test suite" `
        -Arguments @("-m", "pytest", "tests/", "-q")

    $Timer.Stop()

    Write-Host ""
    Write-Host "============================================"
    Write-Host "FEATURE ENGINEERING PIPELINE COMPLETED" -ForegroundColor Green
    Write-Host "Partition integrity: PASSED"
    Write-Host "Cross-validation integrity: PASSED"
    Write-Host "Automated tests: PASSED"
    Write-Host "Runtime: $($Timer.Elapsed.TotalSeconds.ToString('F2')) seconds"
    Write-Host "============================================"
}
finally {
    Pop-Location
}
