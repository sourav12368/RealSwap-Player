@echo off
setlocal EnableExtensions

set "ROOT_DIR=%~dp0"
set "RUST_REL=%ROOT_DIR%target\release\realswap-player.exe"
set "RUST_DBG=%ROOT_DIR%target\debug\realswap-player.exe"

if exist "%RUST_REL%" (
    if "%~1"=="" (
        start "" /D "%ROOT_DIR%" "%RUST_REL%"
    ) else (
        start "" /D "%ROOT_DIR%" "%RUST_REL%" --video "%~1"
    )
    exit /b 0
)

if exist "%RUST_DBG%" (
    if "%~1"=="" (
        start "" /D "%ROOT_DIR%" "%RUST_DBG%"
    ) else (
        start "" /D "%ROOT_DIR%" "%RUST_DBG%" --video "%~1"
    )
    exit /b 0
)

set "VENV_PYW=%ROOT_DIR%..\open-swapface\backend\.venv\Scripts\pythonw.exe"
set "VENV_PY=%ROOT_DIR%..\open-swapface\backend\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Could not find RealSwap Player binary or Python venv.
    pause
    exit /b 1
)

if "%~1"=="" (
    if exist "%VENV_PYW%" (
        start "" /D "%ROOT_DIR%" "%VENV_PYW%" "%ROOT_DIR%player_gui.py"
    ) else (
        start "" /D "%ROOT_DIR%" "%VENV_PY%" "%ROOT_DIR%player_gui.py"
    )
) else (
    if exist "%VENV_PYW%" (
        start "" /D "%ROOT_DIR%" "%VENV_PYW%" "%ROOT_DIR%player_gui.py" --video "%~1"
    ) else (
        start "" /D "%ROOT_DIR%" "%VENV_PY%" "%ROOT_DIR%player_gui.py" --video "%~1"
    )
)
endlocal
