#!/bin/sh
# Sets up a Python environment on first use, then runs everything.
# Usage: ./run.sh [--image]     (--image also writes all results to one image, outputs/summary.png)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
    python3 -m venv .venv
    .venv/bin/pip install --quiet -r requirements.txt
fi
.venv/bin/python run.py "$@"
