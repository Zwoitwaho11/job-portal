@echo off
title CareerLink SA
cd /d "%~dp0"
echo ============================================================
echo   CareerLink SA - AI job portal
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 goto nopython

rem --- create the virtual environment the first time, or if it was copied from another computer ---
if not exist "venv\Scripts\python.exe" goto setup
"venv\Scripts\python.exe" -c "import flask" >nul 2>nul
if errorlevel 1 goto setup
goto run

:setup
echo First start on this computer: setting up. This takes about 1 minute and needs internet.
if exist venv rmdir /s /q venv
python -m venv venv
if errorlevel 1 goto failed
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Setup complete.

:run
echo.
echo Starting the system. Your browser will open in a few seconds.
echo Keep this window open while you use CareerLink SA. Close it to stop the system.
echo.
start "" cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:5000"
"venv\Scripts\python.exe" app.py
pause
exit /b

:nopython
echo Python is not installed on this computer, or it is not on the PATH.
echo 1. Download Python from https://www.python.org/downloads/
echo 2. During installation, tick "Add Python to PATH".
echo 3. Double-click START-CareerLink.bat again.
pause
exit /b

:failed
echo.
echo Setup failed. Check the internet connection and try again.
echo See HOW-TO-RUN.txt or the User Manual, section 11 Troubleshooting.
pause
exit /b
