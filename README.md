# Encrypted Network Traffic Classification with GNNs

> Graph Neural Networks vs classical ML baselines on CIC-IDS2017 — with honest evaluation under a strict time-based split.

---

## Overview

This project investigates whether Graph Neural Networks (GNNs) can outperform classical machine learning models for classifying encrypted network traffic flows into attack categories, using **flow metadata only** (no payload inspection).

Network flows are modelled as a graph where nodes are flows and edges connect flows that share feature-space proximity (k-NN cosine similarity). A 3-layer Graph Attention Network (GAT) with an MLP classification head is compared against six baselines under a rigorous, leak-free evaluation protocol.

> **Note:** `venv/`, `data/`, split artifacts, and model checkpoints are git-ignored. Keep only source and lightweight configs in version control.

## Current Pipeline (TODO Baseline)

The active implementation now includes:

- UNSW-NB15 preprocessing in `src/preprocess_unsw.py`
- Real conversation graph construction in `src/graph_builder.py` via `(srcip, dstip, dsport, proto)` keys
- Inductive training/evaluation using `NeighborLoader` (no test-to-test message passing)
- `FocalLoss` for class imbalance in GNN training
- E-GraphSAGE baseline in `src/model.py`
- Single-command orchestrator in `run_all.py`

Quick run:

```bash
python run_all.py --dataset unsw_nb15 --model all --seeds 42 43 44 45 46 --split_mode time --eval_mode inductive
```

---

## Dataset

**CIC-IDS2017** — Canadian Institute for Cybersecurity Intrusion Detection dataset  
Source: `mdalamintalukder/cicids2017` on Kaggle  
Size: ~2.8M rows across 8 CSV files (Monday–Friday captures)

| Class | Label | Samples |
|---|---|---|
| BENIGN | 0 | 2,273,097 |
| DoS/DDoS | 1 | 380,699 |
| PortScan | 2 | 158,930 |
| Bot | 3 | 1,966 |
| WebAttack/BruteForce | 4 | 13,835 |
| ~~Infiltration~~ | ~~5~~ | ~~36~~ — **excluded** |

Infiltration (class 5) is excluded from all experiments — 36 samples is insufficient for reliable evaluation. All models use `NUM_CLASSES = 5` with contiguous labels 0–4.

---

## Models

| Model | Type | Description |
|---|---|---|
| **GNN** | Graph | 3-layer GAT + MLP head |
| MLP | Neural | 3-layer feedforward baseline |
| CNN1D | Neural | 1D convolutional baseline |
| TabTransformer | Neural | Transformer for tabular data |
| Random Forest | Tree | Scikit-learn RF |
| XGBoost | Tree | Gradient boosted trees |
| LightGBM | Tree | Fast gradient boosting |

---

## Graph Construction

Two edge construction modes are supported:

| Mode | Flag | Description |
|---|---|---|
| **k-NN** (default) | `--edge_mode knn` | Connects each flow to its 10 nearest neighbors in feature space (cosine similarity). Provides meaningful relational signal without requiring real IP/timestamp data. |
| Conversation | `--edge_mode conversation` | Connects flows sharing source/destination IP within a temporal window. Requires real metadata columns. |

k-NN is the default because the Kaggle version of CIC-IDS2017 lacks Source IP, Destination IP, and Timestamp columns — these were synthesized from row indices and filenames, producing meaningless conversation edges.

---

## Experimental Setup

- **Split strategy:** Time-based — Monday–Wednesday train, Thursday val, Friday test
- **Graph construction:** k-NN feature-similarity (k=10, cosine metric)
- **Class balancing:** Stratified sampling at 2,000 flows per class (9,966 total nodes)
- **SMOTE:** Applied to training split only (leakage-safe)
- **Seeds:** 5 seeds per model (42, 43, 44, 45, 46)
- **Epochs:** 60 max with early stopping (patience=8)
- **Evaluation:** Macro F1, Bot F1, Accuracy — mean ± std across 5 seeds
- **Significance:** Welch t-test with 95% confidence intervals

---

## Evaluation Splits

`graph_builder.py` supports three evaluation modes:
- `random`: classic stratified split
- `time`: chronological holdout (earliest train, latest test)
- `host`: strict host-disjoint holdout (cross-partition flows dropped)

---

## Leakage Protections

- SMOTE is applied **only** to the training split
- Validation/test are guaranteed non-synthetic
- Automated assertion fails if synthetic nodes appear in val/test

---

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

### Dataset

The project uses the **CIC-IDS2017** dataset. You need to download it and place the CSV files in the correct location.
To keep all downloads inside this repository (no C: user cache), use a project-local
Kaggle cache path and dataset output directory.

**Option 1: Download from Kaggle**
```python
import os
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = ".cache/kagglehub"
data_path = kagglehub.dataset_download(
  "mdalamintalukder/cicids2017",
  output_dir="data/raw",
)
# CSVs should end up under data/raw/...
```

**UNSW-NB15 (used by the default pipeline)**
```python
import os
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = ".cache/kagglehub"
unsw_path = kagglehub.dataset_download(
  "mrwellsdavid/unsw-nb15",
  output_dir="data/raw_unsw",
)
```

`python run_all.py --dataset unsw_nb15 ...` now forwards this same project-local cache/output behavior via `src/preprocess_unsw.py`.

**Option 2: Manual download**
1. Download CIC-IDS2017 from the original source or Kaggle
2. Extract the CSV files to: `data/raw/MachineLearningCVE/`

Expected structure:
```
data/raw/MachineLearningCVE/
  ├── Monday-WorkingHours.pcap_ISCX.csv
  ├── Tuesday-WorkingHours.pcap_ISCX.csv
  ├── Wednesday-workingHours.pcap_ISCX.csv
  ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
  ├── Thursday-WorkingHours-Afternoon-Infiltration.pcap_ISCX.csv
  ├── Friday-WorkingHours-Morning.pcap_ISCX.csv
  ├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
  └── Friday-WorkingHours.pcap_ISCX.csv
```

### One-Command Reproduce

```bash
bash scripts/reproduce.sh
```

Windows:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/reproduce.ps1
```

The reproduce script:
1. Preprocesses raw flows
2. Builds leakage-safe graph splits using `time` holdout + k-NN edges
3. Trains all baselines across 5 seeds
4. Evaluates checkpoints and generates significance report + confidence intervals

---

## Jupyter Notebook (Interactive)

For step-by-step experimentation with visual feedback, use the provided notebook:

```bash
jupyter notebook notebooks/kaggle/encrypted_traffic_gnn_kaggle_experiments.ipynb
```

The notebook is **environment-aware** and works both **locally** and on **Kaggle**:
- Auto-detects Kaggle (`/kaggle/working`) or uses current working directory locally
- Runs preprocessing → graph construction → training → evaluation interactively
- Includes smoke tests, ablation studies, and significance testing

**Notebook workflow:**
1. **Environment Setup** — GPU check, dependency installation
2. **Data Acquisition** — Local data or Kaggle download via `kagglehub`
3. **Project Setup** — PYTHONPATH, output directories
4. **Preprocessing** — CSV loading, label encoding, feature scaling
5. **Graph Construction** — Time-based split, k-NN edges, SMOTE on train only
6. **Smoke Test** — Single GNN train + evaluate to validate pipeline
7. **k-NN Ablation** — Baseline comparison against GNN
8. **Full Experiments** — All 7 models × 5 seeds via `src/run_experiments.py`
9. **Significance Report** — Welch t-tests, 95% CIs
10. **Window Size Ablation** — Edge window sensitivity analysis

> **Note:** The notebook uses the existing `src/` source files directly — it does not copy or overwrite them.

---

## Usage

### Build graph
```bash
python src/graph_builder.py --split_mode time --window_size 30 --edge_mode knn --skip_ablation
```

### Train one model
```bash
python src/train.py --model_type gnn --seed 42 --split_mode time --window_size 30
```

### Train all models across multiple seeds
```bash
python src/run_experiments.py \
  --models gnn,mlp,rf,xgboost,lightgbm,cnn1d,tabtransformer \
  --seeds 42,43,44,45,46 \
  --split_mode time \
  --window_size 30
```

### Generate significance report
```bash
python src/evaluate.py --significance_only --split_mode time --window_size 30
```

---

## Results

Outputs:
- `results/significance_report.txt` / `.csv`
- `results/ablation_window_sizes.csv`
- `results/runs/*.json` (per-run metrics with `y_true`/`y_pred`)
- `results/metrics.txt`

---

## Deployment Interface

Stable inference contract (`v1`) available via:
- **CLI:** `src/predict.py`
- **API:** `src/api.py` (`/v1/predict`)

```bash
# CLI demo
python src/predict.py --demo --model_type gnn --seed 42 --split_mode time --window_size 30

# API server
uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000
```

---

## Known Limitations

**Dataset:**
- Synthetic lab traffic — not real-world network captures
- CIC-IDS2017 lacks Source IP / Destination IP / Timestamp columns in this Kaggle version
- Infiltration class excluded (n=36)
- Severe class imbalance (BENIGN = 80% of raw data)
- Known label noise in CIC-IDS2017 (Web Attack encoding artifacts)

**Evaluation:**
- Friday test set is 65% PortScan — WebAttack class entirely absent from test split
- Bot detection near-zero for all models due to temporal distribution shift
- Single dataset — generalisability not validated

**Model:**
- k-NN graph edges leak label information if k is too large (mitigated by k=10)
- 60 epoch training limit — TabTransformer shows high variance suggesting training instability

---

## Project Structure

```
src/
  config.py           — Central path and artifact config (NUM_CLASSES=5)
  preprocess.py       — CSV loading, cleaning, label encoding, scaling
  graph_builder.py    — PyG graph construction (k-NN / conversation edges), time split, SMOTE
  model.py            — GNN (GAT), MLP, CNN1D, TabTransformer
  train.py            — Training loop, early stopping, artifact saving
  evaluate.py         — Metrics, t-SNE, significance report
  run_experiments.py  — Multi-seed orchestration
  predict.py          — Inference CLI
  api.py              — FastAPI HTTP endpoint

data/
  processed/          — Scaled features, label encoder, scaler
  splits/             — Train/val/test PyG graph objects (.pt)

results/
  models/             — Saved model checkpoints
  runs/               — Per-seed JSON metrics (includes y_true/y_pred)
  plots/              — t-SNE embeddings
  significance_report.txt
  significance_report.csv
  ablation_window_sizes.csv
```

---

## CI

GitHub Actions pipeline (`.github/workflows/ci.yml`) runs:
- lint (`ruff`), type check (`mypy`), tests (`pytest`), smoke train/eval

## Docker

```bash
docker build -t encrypted-traffic-gnn:latest .
docker run --rm -it encrypted-traffic-gnn:latest
```

---

## Platform

- Kaggle Notebook, T4 GPU (x2)
- PyTorch 2.10, CUDA 12.8, Python 3.12
- PyTorch Geometric (latest)

---

## Citation

```
@misc{gnn-ids2017,
  title  = {Encrypted Network Traffic Classification with Graph Neural Networks},
  year   = {2026},
  note   = {CIC-IDS2017, time-based evaluation, 7-model comparison, k-NN graph}
}
```
