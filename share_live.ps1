# Project Imager — One-Click Public GPU Share via Cloudflare Quick Tunnel
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "`nStarting Project Imager (Unified FastAPI + React + RTX GPU) on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 3
Write-Host "Opening Cloudflare Quick Tunnel (copy the https://....trycloudflare.com link below!)`n" -ForegroundColor Green
& "$Root\cloudflared.exe" tunnel --url http://127.0.0.1:8000
