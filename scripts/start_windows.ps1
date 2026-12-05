# ROYALE-MIND Windows Startup Script
$ErrorActionPreference = "Stop"

Write-Host "Starting ROYALE-MIND FastAPI + Phaser 3 Server at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe main.py --mode server --port 8000
