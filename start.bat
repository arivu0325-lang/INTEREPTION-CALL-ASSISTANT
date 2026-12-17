@echo off
cd /d "%~dp0"
echo Restarting Qwen3 Voice Agent (Groq Cloud API)...

:: Stop any previous python server.py still listening on port 8765
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $p = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue; if ($p -and $p.ProcessName -like 'python*') { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } }"
timeout /t 1 /nobreak >nul

python server.py --open
pause
