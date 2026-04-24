param(
  [string]$Seeds = "42,43,44,45,46",
  [string]$SplitMode = "time",
  [int]$WindowSize = 30
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $projectRoot

$pythonCandidates = @(
  (Join-Path $projectRoot "venv\Scripts\python.exe"),
  (Join-Path $projectRoot ".venv\Scripts\python.exe")
)
$pythonExe = $pythonCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $pythonExe) {
  throw "No project-local venv found. Create one at venv or .venv before running reproduce.ps1."
}

$env:KAGGLEHUB_CACHE = Join-Path $projectRoot ".cache\kagglehub"
New-Item -ItemType Directory -Path $env:KAGGLEHUB_CACHE -Force | Out-Null

Write-Host "[reproduce] using python: $pythonExe"
Write-Host "[reproduce] KAGGLEHUB_CACHE=$env:KAGGLEHUB_CACHE"

Write-Host "[reproduce] installing dependencies"
& $pythonExe -m pip install --upgrade pip
& $pythonExe -m pip install -r requirements.lock.txt

$seedArgs = $Seeds -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }

$rawFiles = Get-ChildItem -Path data/raw -Filter *.csv -ErrorAction SilentlyContinue
if (-not $rawFiles) {
  Write-Host "[reproduce] no raw CIC-IDS2017 files found. Running smoke test."
  & $pythonExe -m pytest tests/test_integration_pipeline.py
  exit 0
}

Write-Host "[reproduce] running single-command pipeline"
& $pythonExe run_all.py --dataset cicids2017 --model all --seeds $seedArgs --split_mode $SplitMode --eval_mode transductive --window_size $WindowSize --max_epochs 60 --kagglehub_cache $env:KAGGLEHUB_CACHE

Write-Host "[reproduce] complete"
