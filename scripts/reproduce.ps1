param(
  [string]$Seeds = "42,43,44,45,46",
  [string]$SplitMode = "time",
  [int]$WindowSize = 30
)

$ErrorActionPreference = "Stop"

Write-Host "[reproduce] installing dependencies"
python -m pip install --upgrade pip
pip install -r requirements.lock.txt

$rawFiles = Get-ChildItem -Path data/raw -Filter *.csv -ErrorAction SilentlyContinue
if (-not $rawFiles) {
  Write-Host "[reproduce] no raw CIC-IDS2017 files found. Running smoke test."
  pytest tests/test_integration_pipeline.py
  exit 0
}

Write-Host "[reproduce] step 1/4 preprocess"
python src/preprocess.py

Write-Host "[reproduce] step 2/4 graph build"
python src/graph_builder.py --split_mode $SplitMode --window_size $WindowSize --skip_ablation

Write-Host "[reproduce] step 3/4 multi-seed suite"
python src/run_experiments.py --models gnn,mlp,rf,xgboost,lightgbm,cnn1d,tabtransformer --seeds $Seeds --split_mode $SplitMode --window_size $WindowSize

Write-Host "[reproduce] step 4/4 evaluation"
python src/evaluate.py --model_type all --seed 42 --split_mode $SplitMode --window_size $WindowSize

Write-Host "[reproduce] complete"
