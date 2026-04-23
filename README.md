# Encrypted Network Traffic Malware Classification Using GNNs

> Note: `venv/`, `data/`, split artifacts, and model checkpoints are git-ignored. Keep only source and lightweight configs in version control.

## Datasets
- Primary dataset in this repo: **CIC-IDS2017** flow CSVs from UNB CIC.
- Expected location: `data/raw/*.csv`.
- Current pipeline is built for CIC-IDS2017 label mapping and flow schema.

## Setup (Reproducible)
```bash
# clone
git clone <repo-url>
cd encrypted-traffic-gnn

# environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# pinned dependencies
pip install -r requirements.lock.txt
```

## One-Command Reproduce
```bash
bash scripts/reproduce.sh
```

Windows:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/reproduce.ps1
```

The reproduce script does:
1. Preprocess raw flows.
2. Build leakage-safe graph splits using `time` holdout by default.
3. Train baselines across 5 seeds.
4. Evaluate checkpoints and generate significance report + confidence intervals.

## Evaluation Splits
`graph_builder.py` now supports realistic evaluation modes:
- `random`: classic stratified split.
- `time`: chronological holdout (earliest train, latest test).
- `host`: strict host-disjoint holdout (cross-partition flows dropped).

Example:
```bash
python src/graph_builder.py --split_mode time --window_size 30 --skip_ablation
```

## Leakage Protections
- SMOTE is applied **only** to the training split.
- Validation/test are guaranteed non-synthetic.
- Automated test fails if synthetic nodes appear in val/test.

Run tests:
```bash
pytest
```

## Model Suite
Implemented models:
- `gnn`
- `mlp`
- `cnn1d`
- `tabtransformer`
- `rf`
- `xgboost`
- `lightgbm`

Train one model:
```bash
python src/train.py --model_type gnn --seed 42 --split_mode time --window_size 30
```

Train all models across multiple seeds:
```bash
python src/run_experiments.py \
  --models gnn,mlp,rf,xgboost,lightgbm,cnn1d,tabtransformer \
  --seeds 42,43,44,45,46 \
  --split_mode time \
  --window_size 30
```

## Statistical Reporting
Generate significance report and confidence intervals:
```bash
python src/evaluate.py --significance_only --split_mode time --window_size 30
```

Outputs:
- `results/significance_report.txt`
- `results/significance_report.csv`

## Results and Ablations
- Window-size ablation CSV: `results/ablation_window_sizes.csv`
- Per-run metrics JSON: `results/runs/*.json`
- Evaluation metrics text: `results/metrics.txt`

### Latest Metrics Snapshot
This checkout does not include committed CIC-IDS2017 artifacts by design.
After running `scripts/reproduce.sh`, use the generated `results/significance_report.csv`
as the source of truth for mean/std and 95% CI tables.

## Known Failure Cases
- Rare classes (especially `Infiltration`) remain data-limited and unstable across seeds.
- Host-holdout mode is intentionally strict and may reduce sample count due to cross-host flow drops.
- If `xgboost`/`lightgbm` are missing, those baselines are skipped with explicit warnings.

## Deployment Interface
Stable inference contract (`v1`) is available via:
- CLI: `src/predict.py`
- API: `src/api.py` (`/v1/predict`)

Contract requires:
- `contract_version`
- `model_type`
- `seed`
- full `features` dictionary matching preprocessing schema

Example CLI:
```bash
python src/predict.py --demo --model_type gnn --seed 42 --split_mode time --window_size 30
```

Run API:
```bash
uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000
```

## CI
GitHub Actions pipeline (`.github/workflows/ci.yml`) runs:
- lint (`ruff`)
- type check (`mypy`)
- unit + integration tests (`pytest`)
- smoke train/eval test

## Docker
Build and run:
```bash
docker build -t encrypted-traffic-gnn:latest .
docker run --rm -it encrypted-traffic-gnn:latest
```
