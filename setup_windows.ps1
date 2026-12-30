# One-click Windows Setup & Launch Script for Bearing RUL Prediction
$ErrorActionPreference = "Stop"

Write-Host "=== 1. Checking uv installation ===" -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..." -ForegroundColor Yellow
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}

Write-Host "=== 2. Syncing Python 3.12 + locked dependencies (uv sync) ===" -ForegroundColor Cyan
uv sync

Write-Host "=== 3. Verifying imports ===" -ForegroundColor Cyan
$env:RUL_DATASETS_DATA_ROOT = "datasate"
if (-not (Test-Path "datasate")) { New-Item -ItemType Directory -Path "datasate" | Out-Null }
uv run python -c "import torch, lightning, rul_datasets, scipy, sklearn, requests; print('All imports OK!')"

Write-Host "=== 4. Starting Bearing RUL Web Interface on http://127.0.0.1:8501 ===" -ForegroundColor Green
Start-Process "http://127.0.0.1:8501"
uv run app.py
