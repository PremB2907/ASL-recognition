#!/usr/bin/env bash
set -euo pipefail

# Create isolated virtual environment if missing (never modifies system Python)
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
./venv/bin/python scripts/check_environment.py

