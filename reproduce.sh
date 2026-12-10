#!/usr/bin/env bash
# Reproduces the experiment from a clean virtual environment.
# Usage: bash reproduce.sh <UrbanSound8K folder> <folder for outputs>
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: bash reproduce.sh <UrbanSound8K folder> <folder for outputs>" >&2
    exit 1
fi

DATA_DIR="$1"
BASE_DIR="$2"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

# Check the dataset layout before installing anything.
if [ ! -f "$DATA_DIR/UrbanSound8K.csv" ]; then
    echo "UrbanSound8K.csv not found in $DATA_DIR" >&2
    if [ -f "$DATA_DIR/metadata/UrbanSound8K.csv" ]; then
        echo "It is in metadata/. Move it up one level (see the Data section of the README)." >&2
    fi
    exit 1
fi
for fold in $(seq 1 10); do
    if [ ! -d "$DATA_DIR/fold$fold" ]; then
        echo "fold$fold not found in $DATA_DIR" >&2
        if [ -d "$DATA_DIR/audio/fold$fold" ]; then
            echo "The audio folders are in audio/. Move each one up a level (see the Data section of the README)." >&2
        fi
        exit 1
    fi
done

cd "$REPO_DIR"

# The pinned versions need Python 3.12. Set PYTHON to use another interpreter name.
PYTHON="${PYTHON:-python3.12}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "$PYTHON not found. Install Python 3.12, or set PYTHON to a Python 3.12 interpreter." >&2
    exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "$PYTHON is not Python 3.12." >&2
    exit 1
fi

# Create the environment if it is missing. Delete .venv to start from scratch.
"$PYTHON" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

export URBANSOUND_DIR="$DATA_DIR"
export THESIS_BASE="$BASE_DIR"
python main.py
