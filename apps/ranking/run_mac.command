#!/bin/bash
cd "$(dirname "$0")" || exit 1

if [ ! -f .venv/.installed ]; then
  echo "First run: installing the app. This takes a few minutes..."
  PYTHON=""
  for candidate in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$candidate" >/dev/null 2>&1 \
        && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  done
  if [ -z "$PYTHON" ]; then
    FOUND="$(python3 --version 2>&1 || true)"
    echo "Python 3.10 or newer is needed (found: ${FOUND:-no python3})."
    echo "Install it from https://www.python.org/downloads/ and run this file again."
    read -r -p "Press Enter to close."
    exit 1
  fi
  echo "Using $PYTHON ($("$PYTHON" --version 2>&1))."
  rm -rf .venv
  if ! "$PYTHON" -m venv .venv; then
    echo "Could not create .venv with $PYTHON. Install Python from https://www.python.org/downloads/"
    read -r -p "Press Enter to close."
    exit 1
  fi
  if ! .venv/bin/python -m pip install -r requirements.txt; then
    echo "Installing failed. Check the internet connection and run this file again."
    read -r -p "Press Enter to close."
    exit 1
  fi
  touch .venv/.installed
fi

echo "Starting the app. It opens in your browser; keep this window open while you rank."
.venv/bin/python app.py
