@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m scripts.daily_jobs
exit /b %errorlevel%
