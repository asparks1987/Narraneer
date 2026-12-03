@echo off
setlocal DisableDelayedExpansion

set "SOURCE=%~dp0"
set "DEV_ROOT=%LOCALAPPDATA%\NarraneerDev"
set "NARRANEER_DEV_RUNTIME=%DEV_ROOT%\venv"
set "VENV_PYTHON=%NARRANEER_DEV_RUNTIME%\Scripts\python.exe"
set "HF_HOME=%DEV_ROOT%\huggingface"
set "TORCH_HOME=%DEV_ROOT%\torch-cache"
set "PIP_CACHE_DIR=%DEV_ROOT%\pip-cache"

if not exist "%VENV_PYTHON%" (
    py -3.12 --version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Install Python 3.12 x64 with the Windows py launcher.
        goto :failed
    )
    echo [INFO] Creating the test environment at "%DEV_ROOT%\venv"...
    py -3.12 -m venv "%NARRANEER_DEV_RUNTIME%"
    if errorlevel 1 goto :failed
)

echo [INFO] Checking Narraneer dependencies...
"%VENV_PYTHON%" -I -m pip --disable-pip-version-check install --quiet -r "%SOURCE%requirements.txt"
if errorlevel 1 goto :failed

"%VENV_PYTHON%" -I -c "from importlib.util import find_spec; raise SystemExit(not all(find_spec(name) for name in ('torch', 'torchaudio')))"
if errorlevel 1 (
    echo [INFO] Installing the CPU build of PyTorch and torchaudio...
    "%VENV_PYTHON%" -I -m pip --disable-pip-version-check install --quiet --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
    if errorlevel 1 goto :failed
)

if not exist "%DEV_ROOT%\profile\presets\" (
    mkdir "%DEV_ROOT%\profile\presets"
    if errorlevel 1 goto :failed
)
if not exist "%DEV_ROOT%\profile\presets\Default.json" (
    copy /y "%SOURCE%presets\Default.json" "%DEV_ROOT%\profile\presets\Default.json" >nul
    if errorlevel 1 goto :failed
)

pushd "%DEV_ROOT%\profile"
if errorlevel 1 goto :failed
echo [INFO] Launching Narraneer from the current checkout...
"%VENV_PYTHON%" -E -s -B "%SOURCE%main.py" %*
set "APP_EXIT=%ERRORLEVEL%"
popd
if not "%APP_EXIT%"=="0" goto :failed
exit /b 0

:failed
echo [ERROR] Narraneer could not run. See the details above.
pause
exit /b 1
