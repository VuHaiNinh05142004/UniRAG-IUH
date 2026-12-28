@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "data\iuh\pages.jsonl" goto setup
echo UniRAG - http://127.0.0.1:8765
echo Press Ctrl+C to stop.
".venv\Scripts\python.exe" -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8765
if errorlevel 1 pause
exit /b
:setup
echo Please follow README.md to prepare the environment and data.
pause
