@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m scripts.crypto_jobs
exit /b %errorlevel%
