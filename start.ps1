# Project Imager — One-Click Launcher (Windows PowerShell)
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting Project Imager Backend (FastAPI + CUDA) on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

Write-Host "Starting Project Imager Frontend (Vite + React) on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev"
