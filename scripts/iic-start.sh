#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment missing."
    echo "Run: python3.12 -m venv .venv"
    echo "Then: .venv/bin/pip install -r requirements.txt"
    exit 1
fi

if ! "$PYTHON" -c "import streamlit" 2>/dev/null; then
    echo "Dependencies missing. Installing requirements..."
    "$PYTHON" -m pip install -r requirements.txt
fi

echo "Starting Industrial Intelligence Copilot..."
exec "$ROOT/.venv/bin/streamlit" run app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true
