# ROYALE-MIND Windows Automated Installation Script
$ErrorActionPreference = "Stop"

Write-Host "=== Installing ROYALE-MIND ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python 3.12 virtual environment..."
    py -3.12 -m venv .venv
}

Write-Host "Installing PyTorch (CUDA 13.0 wheel if compatible, else standard)..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Installing frontend dependencies & building Phaser 3 + React bundle..."
npm --prefix frontend install
.\.venv\Scripts\python.exe scripts\generate_sprite_atlases.py
npm --prefix frontend run build

Write-Host "=== Installation Complete! Run .\scripts\start_windows.ps1 to launch ===" -ForegroundColor Green
