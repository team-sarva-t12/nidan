@echo off
rem Double-click to start Nidan on this computer and open its page in the browser.
rem Everything else (choosing an incident, replaying it, investigating it) is done from the page.
rem Close this window to stop Nidan (a replay that is still playing can be resumed from the page later).
setlocal
cd /d "%~dp0"

rem Which Python: the path in .nidan-python (one line, this machine only), else .venv, else python on PATH.
set "PYTHON="
if exist ".nidan-python" set /p PYTHON=<".nidan-python"
if not defined PYTHON if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if not defined PYTHON set "PYTHON=python"

"%PYTHON%" -c "import fastapi, uvicorn, nidan" >nul 2>&1
if errorlevel 1 (
  echo This Python cannot run Nidan: %PYTHON%
  echo Put the full path of the Python that has Nidan's requirements installed into a file named
  echo .nidan-python in this folder, for example:  D:\path\to\envs\nidan\python.exe
  pause
  exit /b 1
)

echo Starting Nidan at http://127.0.0.1:8000/  (this computer only). Close this window to stop it.
start "" cmd /c "timeout /t 5 /nobreak >nul & start "" http://127.0.0.1:8000/"
"%PYTHON%" -m uvicorn nidan.api.main:app --host 127.0.0.1 --port 8000 --workers 1
echo Nidan has stopped.
pause
