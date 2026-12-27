#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$APP_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"

if [ ! -x "$VENV_PY" ]; then
    if ! command -v python3 >/dev/null 2>&1; then
        echo "Nie znaleziono python3. Zainstaluj: sudo apt install python3 python3-venv python3-tk" >&2
        exit 1
    fi
    echo "Tworzenie srodowiska wirtualnego w $VENV_DIR ..."
    if ! python3 -m venv "$VENV_DIR"; then
        echo "Nie udalo sie utworzyc venv. Na Ubuntu zainstaluj: sudo apt install python3-venv python3-tk" >&2
        exit 1
    fi
fi

if ! "$VENV_PY" -c "import tkinter" >/dev/null 2>&1; then
    echo "Brak modulu tkinter. Na Ubuntu zainstaluj: sudo apt install python3-tk" >&2
    exit 1
fi

if ! "$VENV_PY" -c "import cv2, PIL, numpy" >/dev/null 2>&1; then
    echo "Instalowanie zaleznosci..."
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$APP_DIR/requirements.txt"
fi

exec "$VENV_PY" "$APP_DIR/main.py"
