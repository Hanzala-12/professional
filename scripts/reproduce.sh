#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

if [ -x "$PROJECT_ROOT/venv/bin/python" ]; then
  PYTHON_EXE="$PROJECT_ROOT/venv/bin/python"
elif [ -x "$PROJECT_ROOT/venv/Scripts/python.exe" ]; then
  PYTHON_EXE="$PROJECT_ROOT/venv/Scripts/python.exe"
elif [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
  PYTHON_EXE="$PROJECT_ROOT/.venv/bin/python"
elif [ -x "$PROJECT_ROOT/.venv/Scripts/python.exe" ]; then
  PYTHON_EXE="$PROJECT_ROOT/.venv/Scripts/python.exe"
else
  echo "[reproduce] no project-local venv found (expected venv/ or .venv/)."
  exit 1
fi

export KAGGLEHUB_CACHE="$PROJECT_ROOT/.cache/kagglehub"
mkdir -p "$KAGGLEHUB_CACHE"

echo "[reproduce] using python: $PYTHON_EXE"
echo "[reproduce] KAGGLEHUB_CACHE=$KAGGLEHUB_CACHE"

echo "[reproduce] installing dependencies"
"$PYTHON_EXE" -m pip install --upgrade pip
"$PYTHON_EXE" -m pip install -r requirements.lock.txt

shopt -s nullglob
raw_files=(data/raw/*.csv)

if [ ${#raw_files[@]} -eq 0 ]; then
  echo "[reproduce] no raw CIC-IDS2017 CSV files found in data/raw/."
  echo "[reproduce] running smoke pipeline instead (synthetic integration test)."
  "$PYTHON_EXE" -m pytest tests/test_integration_pipeline.py
  exit 0
fi

echo "[reproduce] running single-command pipeline"
"$PYTHON_EXE" run_all.py \
  --dataset cicids2017 \
  --model all \
  --seeds 42 43 44 45 46 \
  --split_mode time \
  --eval_mode transductive \
  --window_size 30 \
  --max_epochs 60 \
  --kagglehub_cache "$KAGGLEHUB_CACHE"

echo "[reproduce] complete"
