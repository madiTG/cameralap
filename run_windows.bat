@echo off
setlocal
set "APP_DIR=%~dp0"
set "VENV_PY=%APP_DIR%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv "%APP_DIR%.venv"
    ) else (
        where python >nul 2>nul
        if not errorlevel 1 (
            python -m venv "%APP_DIR%.venv"
        )
    )
    if not exist "%VENV_PY%" (
        echo Nie znaleziono Pythona 3.
        echo Zainstaluj Python 3.10 lub nowszy z https://www.python.org/downloads/
        echo i zaznacz opcje "Add python.exe to PATH".
        pause
        exit /b 1
    )
)

"%VENV_PY%" -c "import cv2, PIL, numpy, tkinter" >nul 2>nul
if errorlevel 1 (
    echo Instalowanie zaleznosci...
    "%VENV_PY%" -m pip install --disable-pip-version-check --upgrade pip
    "%VENV_PY%" -m pip install --disable-pip-version-check -r "%APP_DIR%requirements.txt"
    if errorlevel 1 (
        echo Nie udalo sie zainstalowac zaleznosci.
        pause
        exit /b 1
    )
)

"%VENV_PY%" "%APP_DIR%main.py"
if errorlevel 1 pause
endlocal
