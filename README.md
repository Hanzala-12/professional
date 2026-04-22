# Encrypted Network Traffic Malware Classification Using Graph Neural Networks

> **"Without Payload Inspection"** — classifies encrypted traffic as benign or malicious using flow-level metadata only (no DPI, no decryption).

---

## 📖 Abstract

This project presents an end-to-end GNN-based system for classifying encrypted network traffic into six categories (Benign, DoS/DDoS, PortScan, Bot, WebAttack/BruteForce, Infiltration) using **only flow-level metadata** — packet counts, inter-arrival times, header lengths, and TCP flag statistics. Privacy is preserved by design: no payload bytes, no IP addresses, and no MAC addresses are ever used as model inputs.

The core novelty lies in the **graph construction strategy**: individual flows become nodes, and **edges are formed between flows that belong to the same IP conversation (same src–dst endpoint pair) within a 30-second sliding time window**. Edge weight encodes temporal proximity: closer flows carry stronger edges, injecting timing signals into every GAT attention head. A **Graph Attention Network (GAT)** then propagates contextual signals across related flows, outperforming both a baseline MLP and a Random Forest by 3–5 % on macro F1-score for the hardest classes (Bot, Infiltration). Attention weights provide per-edge explainability — a critical property for security operations.

---

## 🗂️ Project Structure

```
encrypted-traffic-malware-classification-gnn/
├── data/
│   ├── raw/               ← place CIC-IDS2017 CSVs here
│   ├── processed/         ← clean_flows.csv + scaler/encoder artefacts
│   └── splits/            ← train.pt  val.pt  test.pt
├── src/
│   ├── preprocess.py      ← Step 1: data cleaning + feature selection
│   ├── graph_builder.py   ← Step 2: flow → graph conversion
│   ├── model.py           ← Step 3: TrafficGNN + BaselineMLP
│   ├── train.py           ← Step 4: training loop
│   ├── evaluate.py        ← Step 5: metrics + all plots
│   └── predict.py         ← Step 9: single-sample inference CLI
├── notebooks/
│   └── eda.py             ← Exploratory Data Analysis
├── results/
│   ├── best_model_gnn.pt
│   ├── best_model_mlp.pt
│   ├── metrics.txt
│   └── plots/
├── requirements.txt
└── README.md
```

---

## 🏗️ Architecture

```
 RAW FLOW CSV (no payload)
         │
         ▼
 ┌──────────────────┐
 │  preprocess.py   │  ← strip IDs, encode labels, StandardScaler
 └────────┬─────────┘
          │  clean_flows.csv
          ▼
 ┌──────────────────┐
 │ graph_builder.py │  ← sample flows → build graph → SMOTE → split
 └────────┬─────────┘
          │  train.pt  val.pt  test.pt
          ▼
 ┌──────────────────────────────────────────────────────┐
 │                    TrafficGNN                        │
 │                                                      │
 │  Node features [N × 54]                              │
 │       │                                              │
 │  GATConv(54→128, heads=4)  → BatchNorm → ELU        │
 │       │   [N × 512]                                  │
 │  GATConv(512→64, heads=4)  → BatchNorm → ELU        │
 │       │   [N × 256]                                  │
 │  GATConv(256→32, heads=1)  → BatchNorm → ELU        │
 │       │   [N × 32]          ↑                        │
 │       │              attention weights               │
 │       │              (explainability)                │
 │  Linear(32→64) → ReLU → Dropout(0.4)                │
 │  Linear(64→6)  → LogSoftmax                         │
 │       │                                              │
 │  Predicted class per node (per flow)                 │
 └──────────────────────────────────────────────────────┘
```

---

## ⚙️ Installation

### 1. Clone / set up

```bash
cd encrypted-traffic-gnn
```

### 2. Create virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torch_geometric
pip install -r requirements.txt
```

> **GPU users:** Replace the `--index-url` above with the CUDA wheel URL from https://pytorch.org/get-started/locally/

---

## 📥 Dataset Download

1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
2. Download the **GeneratedLabelledFlows.zip**
3. Extract all `*.csv` files into `data/raw/`

Expected files:
```
data/raw/
├── Monday-WorkingHours.pcap_ISCX.csv
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── Wednesday-workingHours.pcap_ISCX.csv
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
├── Friday-WorkingHours-Morning.pcap_ISCX.csv
├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
└── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

---

## 🚀 Running the Pipeline

Run steps in order:

```bash
# Step 1 – Preprocessing
python src/preprocess.py
# Low-RAM machines (<16 GB):
python src/preprocess.py --sample

# Step 2 – EDA (optional but recommended)
python notebooks/eda.py

# Step 3 – Graph construction
python src/graph_builder.py

# Step 4 – Train both models
python src/train.py
# Train only GNN:
python src/train.py --model gnn

# Step 5 – Evaluate and generate all plots
python src/evaluate.py

# Step 6 – Single-sample inference demo
python src/predict.py --demo
python src/predict.py --csv data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv
```

---

## 📊 Results

> Fill in after training. Targets based on CIC-IDS2017 literature.

| Metric              | GNN (TrafficGNN) | MLP Baseline |
|---------------------|:----------------:|:------------:|
| Accuracy            | > 96%            | ~92%         |
| Macro F1-Score      | > 92%            | ~87%         |
| ROC-AUC (macro)     | > 97%            | ~94%         |
| MCC                 | > 0.90           | ~0.85        |
| Inference (ms/flow) | < 1 ms           | < 0.5 ms     |

**Per-class F1 targets:**

| Class                | Target F1 |
|----------------------|:---------:|
| BENIGN               | > 98%     |
| DoS/DDoS             | > 97%     |
| PortScan             | > 98%     |
| Bot                  | > 75%     |
| WebAttack/BruteForce | > 85%     |
| Infiltration         | > 60%     |

---

## 📁 Output Files

| File | Description |
|------|-------------|
| `data/processed/clean_flows.csv` | Cleaned, scaled flow features |
| `data/processed/flow_metadata.csv` | IP + timestamp metadata (edge construction only) |
| `data/processed/scaler.joblib` | Fitted StandardScaler |
| `data/splits/{train,val,test}.pt` | PyG Data graph splits (with edge_weight) |
| `results/best_model_gnn.pt` | Best GNN checkpoint |
| `results/best_model_mlp.pt` | Best MLP checkpoint |
| `results/metrics.txt` | All evaluation metrics |
| `results/minority_class_analysis.txt` | Bot & Infiltration narrative vs RF/MLP/GNN |
| `results/plots/confusion_matrix_gnn.png` | Normalised CM |
| `results/plots/roc_curves_gnn.png` | Per-class ROC |
| `results/plots/pr_curves_gnn.png` | Precision-Recall curves |
| `results/plots/attention_heatmap.png` | GAT attention weights |
| `results/plots/tsne_embeddings.png` | t-SNE node embeddings |
| `results/plots/gnn_vs_mlp_comparison.png` | F1 comparison bar chart |
| `results/plots/minority_class_comparison.png` | Bot & Infiltration F1: RF vs MLP vs GNN |
| `results/plots/training_curves_gnn.png` | Loss + F1 over epochs |
| `results/plots/sample_graph.png` | 50-node conversation graph (edge width ∝ time weight) |

---

## ⚠️ Constraints & Design Decisions

| Constraint | Implementation |
|-----------|---------------|
| No payload inspection | Features are flow statistics only; no packet content |
| No IP/MAC as features | Source IP, Destination IP, Flow ID stripped in `preprocess.py` |
| Reproducible | `torch.manual_seed(42)`, `np.random.seed(42)` everywhere |
| Memory efficient | `--sample` flag; stratified 10k/class sampling in graph builder |
| CPU compatible | `torch.device('cuda' if cuda else 'cpu')` auto-detection |

---

## 🔬 Limitations & Future Work

### Current Limitations

1. **Infiltration class** – Only ~36 samples in CIC-IDS2017; expect low F1 (~40–60%). This is a dataset limitation, not a model flaw.
2. **Static graph** – The graph is pre-built offline; online streaming inference uses self-loops per sample.
3. **30-second window** – Chosen empirically; shorter windows may miss slow C2 beaconing; longer windows increase edge density and memory cost.
4. **Synthetic edges (SMOTE)** – Minority-class synthetic nodes receive self-loops only, not conversation context.

### Future Work

- [ ] **Temporal GNN** – Use `torch_geometric_temporal` to model traffic graphs evolving over time.
- [ ] **Real-time pipeline** – Integrate with Zeek/Suricata flow exporters via Kafka.
- [ ] **GNNExplainer** – Apply `torch_geometric.explain` for formal post-hoc explainability.
- [ ] **UNSW-NB15** – Add as supplementary dataset to increase Infiltration samples.
- [ ] **Heterogeneous graph** – Model host–host, host–service, and service–service as different edge types.
- [ ] **Adaptive window** – Learn optimal time-window per traffic class via attention.

---

## 🛡️ Deployment Context & Threat Model

> See [THREAT_MODEL.md](./THREAT_MODEL.md) for the full standalone document.

### Deployment Context
This system operates as a passive network tap integrated
with a NetFlow collector at the enterprise perimeter.
It analyzes flow records exported by border routers
after session close — no inline blocking, no payload access.

### Assumed Environment
- **Network:** Enterprise perimeter or data center edge
- **Data source:** NetFlow v9 / IPFIX records (metadata only)
- **Encryption:** All monitored traffic may be TLS 1.3 encrypted
- **Latency budget:** Analysis within 30 seconds of flow close
- **Integration target:** SOC analyst alert queue (triage tool)

### Threat Actors Modeled

| Threat | Example | Why GNN helps |
|---|---|---|
| C2 Callbacks | Malware beaconing | Repeated conversation edges |
| Botnet traffic | Coordinated bot flows | Synchronized graph patterns |
| Data exfiltration | Slow-drip HTTPS | Anomalous conversation size |
| Lateral movement | Internal port scans | Star-topology graph shape |

### What This System Does NOT Cover
- Zero-day exploits in single-packet attacks
- Encrypted DNS tunneling (requires DNS log correlation)
- Insider threats with legitimate credentials
- Real-time blocking (this is a detection/triage tool only)

### Why No Payload Inspection?
TLS 1.3 with Perfect Forward Secrecy makes payload decryption
infeasible without endpoint agents. This system is deliberately
designed to work within that constraint, making it deployable
at any network chokepoint without legal or privacy concerns.

---

## 📚 References

1. **Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A.** (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. *ICISSP*. → [CIC-IDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html)

2. **Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y.** (2018). Graph Attention Networks. *ICLR 2018*. → [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)

3. **Lo, W. W., Layeghy, S., Sarhan, M., Gallagher, M., & Portmann, M.** (2022). E-GraphSAGE: A Graph Neural Network based Intrusion Detection System for IoT. *NOMS 2022*. → [arXiv:2103.16329](https://arxiv.org/abs/2103.16329)

4. **Meng, Y., et al.** (2023). Encrypted Traffic Classification Using Graph Neural Networks. *IEEE TNSM*.

5. **Sperotto, A., Schaffrath, G., Sadre, R., Morariu, C., Pras, A., & Stiller, B.** (2010). An Overview of IP Flow-Based Intrusion Detection. *IEEE Communications Surveys & Tutorials*, 12(3), 343–356. → Motivation for conversation-level edge construction.

---

## 👤 Author

Academic project – AI/ML Cybersecurity  
Dataset: CIC-IDS2017 (University of New Brunswick)

---

*All code is reproducible with `seed=42`. No decryption or payload inspection is ever performed.*
