@echo off
setlocal
cd /d "%~dp0"
set "studio_python=python"
if exist "D:\anaconda\python.exe" set "studio_python=D:\anaconda\python.exe"
"%studio_python%" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=1)" >nul 2>&1
if not errorlevel 1 (
  start "" "http://127.0.0.1:8000/"
  exit /b
)
start "" /b powershell.exe -NoProfile -Command "foreach ($tryIndex in 1..35) {try { $null = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 1; Start-Process 'http://127.0.0.1:8000/'; break } catch { Start-Sleep -Seconds 1 }}"
"%studio_python%" scripts\start_studio.py
if errorlevel 1 pause
