
# Automated exploratory data analysis pipeline.

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Project virtual environment not found."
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
        -Name "1. Dataset partitioning" `
        -Arguments @("-m", "src.split_data")

    Invoke-PythonStep `
        -Name "2. Descriptive statistics" `
        -Arguments @("-m", "src.eda_descriptive")

    Invoke-PythonStep `
        -Name "3. Credit utilisation" `
        -Arguments @("-m", "src.eda_credit_utilisation")

    Invoke-PythonStep `
        -Name "4. Repayment behaviour" `
        -Arguments @("-m", "src.eda_repayment")

    Invoke-PythonStep `
        -Name "5. Financial correlations" `
        -Arguments @("-m", "src.eda_financial")

    Invoke-PythonStep `
        -Name "6. Demographic analysis" `
        -Arguments @("-m", "src.eda_demographics")

    Invoke-PythonStep `
        -Name "7. Automated testing" `
        -Arguments @("-m", "pytest", "tests/", "-q")

    $Timer.Stop()

    Write-Host ""
    Write-Host "========================================"
    Write-Host "EDA PIPELINE COMPLETED SUCCESSFULLY" -ForegroundColor Green
    Write-Host "Runtime: $($Timer.Elapsed.TotalSeconds.ToString('F2')) seconds"
    Write-Host "========================================"
}
finally {
    Pop-Location
}
