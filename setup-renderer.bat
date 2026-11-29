@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m pip install "gradio_client>=1.13,<2" && ".venv\Scripts\python.exe" -m scripts.setup_renderer %*
if errorlevel 1 echo Setup did not finish. See the message above.
pause
