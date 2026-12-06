
# Automated credit risk data preparation pipeline.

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
        -Name "1. Dataset acquisition" `
        -Arguments @("-m", "src.download_data")

    Invoke-PythonStep `
        -Name "2. Raw data validation" `
        -Arguments @("-m", "src.validate_data")

    Invoke-PythonStep `
        -Name "3. Dataset preparation" `
        -Arguments @("-m", "src.prepare_data")

    Invoke-PythonStep `
        -Name "4. Metadata generation" `
        -Arguments @("-m", "src.generate_metadata")

    Invoke-PythonStep `
        -Name "5. Automated testing" `
        -Arguments @("-m", "pytest", "tests/test_data_validation.py", "-q")

    $Timer.Stop()

    Write-Host ""
    Write-Host "========================================"
    Write-Host "DATA PIPELINE COMPLETED SUCCESSFULLY" -ForegroundColor Green
    Write-Host "Runtime: $($Timer.Elapsed.TotalSeconds.ToString('F2')) seconds"
    Write-Host "========================================"
}
finally {
    Pop-Location
}
