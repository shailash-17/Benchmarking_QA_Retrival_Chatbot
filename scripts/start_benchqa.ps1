# BenchQA Local Development Launcher (Two Manual PowerShell Windows)
# Does NOT install background services or Windows startup tasks.

$RepoRoot = Split-Path -Parent $PSScriptRoot
Write-Host "BenchQA — Local Research Dashboard Launcher" -ForegroundColor Cyan
Write-Host "1) FastAPI Backend : http://127.0.0.1:8000 (docs: /docs)"
Write-Host "2) React Dashboard : http://127.0.0.1:5173"
Write-Host "Stop either server by closing its window or pressing Ctrl+C.`n"

Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$RepoRoot'; `$env:HF_HOME = '$RepoRoot\models\hf_cache'; `$env:HF_HUB_OFFLINE = '1'; .venv\Scripts\python.exe -m uvicorn benchqa.api.app:app --host 127.0.0.1 --port 8000"
)

Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$RepoRoot\frontend'; npm run dev"
)
