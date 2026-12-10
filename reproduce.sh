#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$REPO_DIR/data"

if [ ! -f "$DATA_DIR/UrbanSound8K.csv" ]; then
    echo "UrbanSound8K.csv not found in $DATA_DIR" >&2
    if [ -f "$DATA_DIR/metadata/UrbanSound8K.csv" ]; then
        echo "It is in metadata/. Move it up one level (see data/README.md)." >&2
    fi
    exit 1
fi
for fold in $(seq 1 10); do
    if [ ! -d "$DATA_DIR/fold$fold" ]; then
        echo "fold$fold not found in $DATA_DIR" >&2
        if [ -d "$DATA_DIR/audio/fold$fold" ]; then
            echo "The audio folders are in audio/. Move each one up a level (see data/README.md)." >&2
        fi
        exit 1
    fi
done

cd "$REPO_DIR"

PYTHON="${PYTHON:-python3.12}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "$PYTHON not found. Install Python 3.12, or set PYTHON to a Python 3.12 interpreter." >&2
    exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "$PYTHON is not Python 3.12." >&2
    exit 1
fi

"$PYTHON" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
