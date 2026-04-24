# Encrypted Network Traffic Classification with GNNs

> Graph Neural Networks vs classical ML baselines on UNSW-NB15 and CIC-IDS2017 — with honest evaluation under strict temporal splits and inductive NeighborLoader evaluation.

---

## Research Question

> "Does real communication topology provide meaningful graph signal for GNN-based network intrusion detection under strict temporal evaluation?"

---

## Overview

This project investigates whether Graph Neural Networks (GNNs) can outperform classical machine learning models for classifying encrypted network traffic flows into attack categories, using **flow metadata only** (no payload inspection).

Network flows are modelled as a graph where nodes are flows and edges connect flows that share the same `(srcip, dstip, dsport, proto)` conversation key — a real network topology signal, not a feature-space similarity proxy.

A 3-layer Graph Attention Network (GAT) and E-GraphSAGE are compared against five baselines under a rigorous, leak-free evaluation protocol using time-based splits and inductive NeighborLoader evaluation.

> **Note:** `venv/`, `data/`, split artifacts, and model checkpoints are git-ignored. Keep only source and lightweight configs in version control.

---

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Graph edges | Conversation topology `(srcip, dstip, dsport, proto)` | Real network signal; kNN on features is a bait-and-switch |
| Evaluation | Inductive via `NeighborLoader` | No test-to-test message passing |
| Split | Time-based 60/20/20 | Honest temporal evaluation |
| Class imbalance | FocalLoss (GNN) + SMOTE train-only (sklearn) | SMOTE never touches val/test |
| Seeds | 5 seeds per model | Paper-grade reproducibility |
| Significance | Welch t-test + 95% CI | Correct for unequal variance |

---

## Datasets

### UNSW-NB15 (primary — real IPs, real timestamps)

Source: `mrwellsdavid/unsw-nb15` on Kaggle  
Real IP addresses, real Unix timestamps, real protocol labels — required for topological conversation graph.

| Class | Label | Attack Family |
|---|---|---|
| Normal | 0 | — |
| Fuzzers | 1 | Fuzzing attacks |
| Analysis | 2 | Port/vulnerability scanning |
| Backdoors | 3 | Backdoor malware |
| DoS | 4 | Denial of service |
| Exploits | 5 | Exploit attempts |
| Generic | 6 | Generic attacks |
| Reconnaissance | 7 | Reconnaissance |
| Shellcode | 8 | Shellcode injection |
| Worms | 9 | Worm propagation |

### CIC-IDS2017 (legacy ablation — no real IPs)

Source: `mdalamintalukder/cicids2017` on Kaggle  
**Known limitation:** Kaggle version has no real IPs or timestamps — conversation graph cannot be built from real topology. Used only for ablation comparison.

| Class | Label | Samples |
|---|---|---|
| BENIGN | 0 | ~2.27M |
| DoS/DDoS | 1 | ~380K |
| PortScan | 2 | ~159K |
| Bot | 3 | ~1,966 |
| WebAttack/BruteForce | 4 | ~13,835 |
| ~~Infiltration~~ | ~~5~~ | ~~36~~ — **excluded** |

---

## Models

| Model | Type | Description |
|---|---|---|
| **GNN (GAT)** | Graph | 3-layer GAT + MLP head (proposed) |
| **E-GraphSAGE** | Graph | GraphSAGE baseline — Chang & Branco (2021) |
| MLP | Neural | 3-layer feedforward (no graph) |
| CNN1D | Neural | 1D convolutional baseline |
| TabTransformer | Neural | Transformer for tabular data |
| Random Forest | Tree | Scikit-learn RF |
| XGBoost | Tree | Gradient boosted trees |
| LightGBM | Tree | Fast gradient boosting |

---

## Graph Construction

Edges connect flows sharing the same `(srcip, dstip, dsport, proto)` conversation key using **star topology** (hub = first flow in conversation, all others connect bidirectionally to hub).

```python
df['conv_key'] = (df['srcip'].astype(str) + '_' +
                  df['dstip'].astype(str) + '_' +
                  df['dsport'].astype(str) + '_' +
                  df['proto'].astype(str))
```

Isolated flows (conversations of size 1) receive self-loops so GAT can still classify them.

**What is NOT done:**
- No kNN on tabular features (feature-manifold smoothing, not topology)
- No cosine similarity edges
- No synthesized IPs

---

## Evaluation Protocol

- **Split:** Time-based 60/20/20 — no random shuffle
- **Inductive eval:** `NeighborLoader` — test nodes only sample training neighbours
- **No test-to-test message passing** — enforced by `build_inductive_context_graph()`
- **SMOTE:** Applied to training split only — val/test never touched
- **Seeds:** 5 seeds per model (42, 43, 44, 45, 46)
- **Significance:** Welch t-test with 95% confidence intervals
- **Metrics:** Macro F1, Bot F1, Accuracy

---

## Quick Start

### 1. Clone and Setup Environment

```bash
git clone https://github.com/Hanzala-12/encrypted-traffic-malware-classification-gnn.git
cd encrypted-traffic-malware-classification-gnn

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Kaggle Credentials

UNSW-NB15 is downloaded automatically via kagglehub. Configure Kaggle API credentials:

**Option 1:** Environment variables
```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

**Option 2:** Kaggle config file
```bash
mkdir -p ~/.kaggle
echo '{"username":"your_username","key":"your_api_key"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Get your API key from: https://www.kaggle.com/settings/account

### 3. Run Experiments

The notebook handles dataset download, preprocessing, training, and evaluation automatically:

```bash
# Option A: Jupyter Notebook (recommended)
jupyter notebook notebooks/experiments.ipynb
# Then run all cells

# Option B: Command line
python run_all.py \
  --dataset unsw_nb15 \
  --model all \
  --seeds 42 43 44 45 46 \
  --split_mode time \
  --eval_mode inductive
```

**Expected runtime:** 2-4 hours on GPU, 8-12 hours on CPU for full experiments (7 models × 5 seeds)

---

## One-Command Reproduce

For automated reproduction of all experiments:

```bash
# Full pipeline: preprocess → build graph → train all models → evaluate
python run_all.py \
  --dataset unsw_nb15 \
  --model all \
  --seeds 42 43 44 45 46 \
  --split_mode time \
  --eval_mode inductive
```

**Windows PowerShell:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts/reproduce.ps1
```

**What this does:**
1. Downloads and preprocesses UNSW-NB15 (normalise, encode, scale, sort by timestamp)
2. Builds conversation graph with time-based 60/20/20 split
3. Trains all 7 models across 5 seeds with FocalLoss / SMOTE
4. Evaluates with inductive NeighborLoader
5. Generates significance report (Welch t-tests, 95% CIs)
6. Produces all 4 results tables in `results/tables/`

**Expected outputs:**
- `results/runs/` — 35 JSON files (7 models × 5 seeds)
- `results/tables/` — 5 CSV files (4 paper tables + latency benchmark)
- `results/significance_report.txt` — Statistical analysis
- `results/plots/` — Visualizations

---

## Jupyter Notebook Workflow

For interactive exploration and experimentation:

```bash
jupyter notebook notebooks/experiments.ipynb
```

The notebook provides:
- Step-by-step execution with progress tracking
- Automatic dataset download and preprocessing
- Training all models on both UNSW-NB15 and CIC-IDS2017
- Real-time results visualization
- Comprehensive experimental summary

**Recommended for:** First-time users, exploratory analysis, and result visualization

---

## Results Tables

After running the full pipeline, four tables are written to `results/tables/`:

| File | Contents |
|---|---|
| `table1_main_results.csv` | 7 models × 2 datasets × 5 seeds — Macro F1, Accuracy, Bot F1, p-value vs MLP |
| `table2_graph_ablation.csv` | MLP vs GAT (kNN) vs GAT (conv) vs E-GraphSAGE |
| `table3_conversation_density.csv` | Min flows per conversation: 2, 5, 10, 20 |
| `table4_prior_work.csv` | E-GraphSAGE vs GAT (conv) on UNSW-NB15 |
| `inference_latency.csv` | Single-flow end-to-end latency (must be <100ms) |

Generate tables from existing run files:
```bash
python src/generate_tables.py --split_mode time --window_size 30
```

---

## Advanced Usage

### Individual Pipeline Steps

For granular control over the pipeline:

#### 1. Preprocess Dataset
```bash
python src/preprocess_unsw.py
```

#### 2. Build Conversation Graph
```bash
python src/graph_builder.py --dataset unsw_nb15 --split_mode time
```

#### 3. Train Single Model
```bash
python src/train.py \
  --model_type gnn \
  --seed 42 \
  --dataset unsw_nb15 \
  --eval_mode inductive
```

#### 4. Train All Models (Multi-Seed)
```bash
python src/run_experiments.py \
  --models gnn,egraphsage,mlp,rf,xgboost,lightgbm,cnn1d,tabtransformer \
  --seeds 42,43,44,45,46 \
  --dataset unsw_nb15 \
  --split_mode time
```

#### 5. Generate Significance Report
```bash
python src/evaluate.py \
  --significance_only \
  --dataset unsw_nb15 \
  --split_mode time
```

#### 6. Generate Results Tables
```bash
python src/generate_tables.py \
  --split_mode time \
  --window_size 30
```

### Inference and Deployment

#### CLI Inference Demo
```bash
python src/predict.py --demo --model_type gnn --seed 42
```

#### REST API Server
```bash
uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000

# Test endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [...], "model_type": "gnn", "seed": 42}'
```

#### Docker Deployment
```bash
docker build -t encrypted-traffic-gnn:latest .
docker run -p 8000:8000 encrypted-traffic-gnn:latest
```

---

## Known Limitations

See [LIMITATIONS.md](LIMITATIONS.md) for the full append-only list. Key limitations:

1. CIC-IDS2017 Kaggle version has no real IPs or timestamps — graph edges reconstructed synthetically
2. CIC-IDS2017 contains 30-40% duplicate rows and ~10-15% label noise
3. CIC-IDS2017 uses 2011-era IRC bots, not modern C2 malware
4. CIC-IDS2017 Friday test set is 65% PortScan, zero WebAttack — temporal distribution shift
5. Infiltration class excluded from all experiments (n=36, insufficient)
6. Conversation graph requires real IP addresses — unavailable in some dataset versions
7. NeighborLoader introduces approximation error vs full-graph inference
8. Production deployment requires real-time conversation index maintenance at line rate

---

## Project Structure

```
encrypted-traffic-gnn/
├── src/                          # Source code
│   ├── config.py                 # Central configuration and paths
│   ├── preprocess.py             # CIC-IDS2017 preprocessing (legacy)
│   ├── preprocess_unsw.py        # UNSW-NB15 preprocessing (primary)
│   ├── graph_builder.py          # Conversation graph construction
│   ├── model.py                  # Neural network architectures
│   ├── train.py                  # Training loop with FocalLoss
│   ├── evaluate.py               # Evaluation and significance testing
│   ├── run_experiments.py        # Multi-seed orchestration
│   ├── generate_tables.py        # Results table generation
│   ├── predict.py                # Inference CLI
│   ├── api.py                    # FastAPI REST endpoint
│   ├── inference_contract.py     # API contract definitions
│   └── visualize.py              # Plotting utilities
│
├── tests/                        # Unit and integration tests
│   ├── conftest.py               # Pytest configuration
│   ├── test_preprocess_units.py  # Preprocessing unit tests
│   ├── test_leakage_guard.py     # No test-to-test leakage verification
│   ├── test_split_modes.py       # Conversation edge correctness
│   ├── test_smote_train_only.py  # SMOTE isolation tests
│   └── test_integration_pipeline.py  # End-to-end smoke test
│
├── notebooks/                    # Jupyter notebooks
│   ├── experiments.ipynb         # Full experimental pipeline
│   └── eda.py                    # Exploratory data analysis
│
├── paper/                        # Paper artifacts
│   ├── research_question.md      # Research question and hypotheses
│   ├── abstract.md               # Paper abstract
│   ├── related_work.md           # Related work section
│   └── limitations_section.md    # Limitations section
│
├── scripts/                      # Automation scripts
│   ├── reproduce.sh              # Linux/macOS reproduction script
│   └── reproduce.ps1             # Windows PowerShell script
│
├── .github/workflows/            # CI/CD
│   └── ci.yml                    # GitHub Actions workflow
│
├── data/                         # Data directory (git-ignored)
│   ├── raw_unsw/                 # UNSW-NB15 raw CSVs
│   ├── processed_unsw/           # Preprocessed features
│   └── splits/                   # Train/val/test splits
│
├── results/                      # Outputs (git-ignored)
│   ├── models/                   # Saved model checkpoints
│   ├── runs/                     # Per-seed JSON metrics
│   ├── plots/                    # Visualizations
│   ├── tables/                   # Paper results tables
│   └── significance_report.txt   # Statistical analysis
│
├── run_all.py                    # Single-command entry point
├── requirements.txt              # Python dependencies (pinned)
├── requirements.lock.txt         # Locked dependency versions
├── pyproject.toml                # Project metadata
├── Dockerfile                    # Docker container definition
├── LICENSE                       # MIT License
├── LIMITATIONS.md                # Known limitations (append-only)
└── README.md                     # This file
```

---

## Testing

Run the full test suite:

```bash
pytest tests/ -v
```

Run specific test categories:

```bash
# Unit tests only
pytest tests/test_preprocess_units.py -v

# Leakage guard verification
pytest tests/test_leakage_guard.py -v

# SMOTE isolation tests
pytest tests/test_smote_train_only.py -v

# Integration test
pytest tests/test_integration_pipeline.py -v
```

**Test Coverage:**
- ✅ Label encoding, normalization, missing value handling
- ✅ No test-to-test message passing via NeighborLoader
- ✅ Conversation edges connect only same-key flows
- ✅ SMOTE never touches val/test splits
- ✅ End-to-end pipeline smoke test

---

## Continuous Integration

GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push:

1. **Lint:** `ruff check src/ tests/`
2. **Type Check:** `mypy src/ --ignore-missing-imports`
3. **Tests:** `pytest tests/ -v`
4. **Smoke Train/Eval:** Quick sanity check on sample data

---

## Output Files

After running experiments, the following files are generated:

| Path | Description |
|---|---|
| `results/runs/*.json` | Per-seed metrics with `y_true`/`y_pred` arrays |
| `results/tables/table1_main_results.csv` | 7 models × 2 datasets comparison |
| `results/tables/table2_graph_ablation.csv` | Graph construction ablation |
| `results/tables/table3_conversation_density.csv` | Conversation sparsity analysis |
| `results/tables/table4_prior_work.csv` | E-GraphSAGE vs GAT comparison |
| `results/tables/inference_latency.csv` | Single-flow latency benchmark |
| `results/significance_report.txt` | Welch t-tests and 95% CIs |
| `results/plots/*.png` | t-SNE embeddings and visualizations |
| `results/models/*.pt` | Saved PyTorch model checkpoints |
| `results/models/*.joblib` | Saved sklearn model checkpoints |

---

## Docker Deployment

Build and run the containerized application:

```bash
# Build image
docker build -t encrypted-traffic-gnn:latest .

# Run container
docker run --rm -it encrypted-traffic-gnn:latest

# Run with API server
docker run -p 8000:8000 encrypted-traffic-gnn:latest uvicorn api:app --host 0.0.0.0
```

---

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@misc{gnn-ids-2026,
  title  = {Encrypted Network Traffic Classification with Graph Neural Networks:
            A Rigorous Benchmark under Temporal Evaluation},
  author = {Hanzala Yaqoob},
  year   = {2026},
  note   = {UNSW-NB15 + CIC-IDS2017, conversation-graph GAT vs E-GraphSAGE,
            time-based split, inductive NeighborLoader evaluation, 7-model comparison},
  url    = {https://github.com/Hanzala-12/encrypted-traffic-malware-classification-gnn}
}
```

---

## Related Work

This project builds upon and compares against:

- **TFE-GNN** — WWW 2023: Temporal flow-based GNN for intrusion detection
- **E-GraphSAGE** — Chang & Branco (2021): "Graph-based solutions with residuals for intrusion detection: The modified E-GraphSAGE"
- **DE-GNN** — Computer Networks 2024: Deep ensemble GNN for network security
- **MalDiscovery** — Information Sciences 2023: Malware discovery using graph neural networks

---

## License

MIT License - see [LICENSE](LICENSE) file for details.

---

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

**Development Guidelines:**
- Follow PEP 8 style guide
- Add tests for new features
- Update documentation as needed
- Ensure all tests pass before submitting PR

---

## Acknowledgments

- **UNSW-NB15 Dataset:** Moustafa & Slay (2015)
- **CIC-IDS2017 Dataset:** Canadian Institute for Cybersecurity
- **PyTorch Geometric:** Fey & Lenssen (2019)
- **E-GraphSAGE Baseline:** Chang & Branco (2021)

---

## Contact

For questions, issues, or collaboration opportunities:

- **GitHub Issues:** [https://github.com/Hanzala-12/encrypted-traffic-malware-classification-gnn/issues](https://github.com/Hanzala-12/encrypted-traffic-malware-classification-gnn/issues)
- **Email:** yaqoobhanzala@gmail.com

---

**Status:** ✅ Production-ready | 🧪 Research code | 📊 Reproducible experiments
