@echo off
rem One-command start for Windows: sets up Python packages on the first run, then starts the platform and opens it.
setlocal
cd /d "%~dp0"
set VENV=backend\.venv

if exist "%VENV%\Scripts\python.exe" goto :check
echo [setup] Creating a Python environment in %VENV% (first run only)...
where py >nul 2>nul && (py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" && py -3 -m venv "%VENV%") || (python -c "import sys; sys.exit(sys.version_info < (3, 10))" && python -m venv "%VENV%")
if not exist "%VENV%\Scripts\python.exe" (
  echo Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ and run this again.
  exit /b 1
)

:check
if exist "%VENV%\.installed" (
  "%VENV%\Scripts\python.exe" -c "import os, sys; sys.exit(os.path.getmtime('backend/requirements.txt') > os.path.getmtime('backend/.venv/.installed'))"
  if not errorlevel 1 goto :run
)
echo [setup] Installing requirements (a few minutes, first run only)...
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul
"%VENV%\Scripts\python.exe" -m pip install -r backend\requirements.txt || (echo Installing the requirements failed; see the messages above. & exit /b 1)
echo ok> "%VENV%\.installed"

:run
"%VENV%\Scripts\python.exe" backend\serve.py %*
