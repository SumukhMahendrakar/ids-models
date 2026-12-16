#!/usr/bin/env sh
# One-command start for macOS / Linux: sets up Python packages on the first run, then starts the platform and opens it.
set -e
cd "$(dirname "$0")"
VENV=backend/.venv

if [ ! -x "$VENV/bin/python" ]; then
  PY=$(command -v python3 || command -v python || true)
  if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "Python 3.10 or newer is needed: https://www.python.org/downloads/" >&2
    exit 1
  fi
  echo "[setup] Creating a Python environment in $VENV (first run only)..."
  "$PY" -m venv "$VENV"
fi

if [ ! -f "$VENV/.installed" ] || [ backend/requirements.txt -nt "$VENV/.installed" ]; then
  echo "[setup] Installing requirements (a few minutes, first run only)..."
  "$VENV/bin/python" -m pip install --upgrade pip >/dev/null
  "$VENV/bin/python" -m pip install -r backend/requirements.txt
  echo ok > "$VENV/.installed"
fi

exec "$VENV/bin/python" backend/serve.py "$@"
