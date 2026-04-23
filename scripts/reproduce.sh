#!/usr/bin/env bash
set -euo pipefail

echo "[reproduce] installing dependencies"
python -m pip install --upgrade pip
pip install -r requirements.lock.txt

shopt -s nullglob
raw_files=(data/raw/*.csv)

if [ ${#raw_files[@]} -eq 0 ]; then
  echo "[reproduce] no raw CIC-IDS2017 CSV files found in data/raw/."
  echo "[reproduce] running smoke pipeline instead (synthetic integration test)."
  pytest tests/test_integration_pipeline.py
  exit 0
fi

echo "[reproduce] step 1/4 preprocess"
python src/preprocess.py

echo "[reproduce] step 2/4 graph build (time holdout)"
python src/graph_builder.py --split_mode time --window_size 30 --skip_ablation

echo "[reproduce] step 3/4 multi-seed model suite"
python src/run_experiments.py \
  --models gnn,mlp,rf,xgboost,lightgbm,cnn1d,tabtransformer \
  --seeds 42,43,44,45,46 \
  --split_mode time \
  --window_size 30

echo "[reproduce] step 4/4 evaluation summary"
python src/evaluate.py --model_type all --seed 42 --split_mode time --window_size 30

echo "[reproduce] complete"
