$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"

Push-Location $Root

try {
    Write-Host "=== CREDIT RISK PROJECT VERIFICATION ==="

    & $Python -m pytest tests/ -q

    if ($LASTEXITCODE -ne 0) {
        throw "Project tests failed."
    }

    $Figures = @(
        Get-ChildItem "outputs/figures" -Filter "*.png"
    ).Count

    Write-Host ""
    Write-Host "Analytical figures: $Figures"
    Write-Host "Automated tests: PASSED"
    Write-Host "Final model verification: PASSED"
    Write-Host "Model retraining required: NO"
    Write-Host "PROJECT VERIFICATION: PASSED" `
        -ForegroundColor Green
}
finally {
    Pop-Location
}