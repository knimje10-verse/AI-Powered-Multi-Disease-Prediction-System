# Permanent launcher for Krupali Nimje's Guided Health Quiz (Multi-Disease Prediction)
# Usage: .\run.ps1
# Opens http://127.0.0.1:8010 (Guided Health Quiz served permanently by FastAPI)

Write-Host "Starting Guided Health Quiz on http://127.0.0.1:8010 ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8010"
& .\venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8010
