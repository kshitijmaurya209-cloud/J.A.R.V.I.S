@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [J.A.R.V.I.S] First-time setup starting...
    set "PY_CMD="
    where py >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY_CMD=py -3"
    ) else (
        where python >nul 2>&1
        if !errorlevel! equ 0 (
            set "PY_CMD=python"
        )
    )

    if "!PY_CMD!"=="" (
        echo [Error] Python 3.10+ was not found on PATH.
        echo Please install Python from https://www.python.org/downloads/ ^(check "Add Python to PATH"^).
        pause
        exit /b 1
    )

    echo [J.A.R.V.I.S] Creating virtual environment .venv...
    !PY_CMD! -m venv .venv
    if !errorlevel! neq 0 (
        echo [Error] Failed to create .venv virtual environment.
        pause
        exit /b 1
    )

    echo [J.A.R.V.I.S] Installing dependencies from requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo [Error] Package installation failed. Check internet connection and try again.
        pause
        exit /b 1
    )
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [J.A.R.V.I.S] Created .env from .env.example.
        echo [J.A.R.V.I.S] Add your AI API key in .env or run "configure ai" inside Jarvis.
    )
)

".venv\Scripts\python.exe" main.py %*
if %errorlevel% neq 0 (
    echo.
    echo [J.A.R.V.I.S] Exited with error code %errorlevel%.
    pause
)
