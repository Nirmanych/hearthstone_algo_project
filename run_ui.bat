@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo Virtual environment not found at "%CD%\.venv\Scripts\streamlit.exe".
    echo Keep run_ui.bat in the project root folder ^(or create a shortcut to it^).
    echo If .venv does not exist yet, create it and run: pip install -r requirements.txt
    pause
    exit /b 1
)

start "" /b cmd /c "timeout /t 2 /nobreak >nul && start "" "http://localhost:8501""
".venv\Scripts\streamlit.exe" run app/app.py --server.headless true --browser.gatherUsageStats false --server.port 8501 %*
if errorlevel 1 (
    echo.
    echo Streamlit exited with an error.
    pause
    exit /b %errorlevel%
)
