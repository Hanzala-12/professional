# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-04-24

### Added
- **Core Features**
  - Conversation-based graph construction using real network topology
  - Inductive evaluation via PyTorch Geometric NeighborLoader
  - Time-based 60/20/20 train/val/test split
  - FocalLoss for class imbalance handling
  - SMOTE train-only augmentation (never touches val/test)
  - Multi-seed training with statistical significance testing (Welch t-tests, 95% CIs)

- **Models**
  - Graph Attention Network (GAT) - 3-layer with MLP head
  - E-GraphSAGE baseline (Chang & Branco 2021)
  - MLP baseline (3-layer feedforward)
  - CNN1D baseline (1D convolutional)
  - TabTransformer baseline (transformer for tabular data)
  - Random Forest baseline
  - XGBoost baseline
  - LightGBM baseline

- **Datasets**
  - UNSW-NB15 support with automatic kagglehub download
  - CIC-IDS2017 legacy support (ablation only)
  - Automatic preprocessing and feature engineering
  - Real timestamp verification and temporal ordering

- **Evaluation**
  - Comprehensive metrics: Macro F1, Bot F1, Accuracy
  - Per-class performance analysis
  - Statistical significance testing across seeds
  - Inference latency benchmarking (<100ms requirement)
  - t-SNE embedding visualization

- **Results Generation**
  - Table 1: Main results (7 models × 2 datasets)
  - Table 2: Graph ablation study
  - Table 3: Conversation density analysis
  - Table 4: Prior work comparison
  - Automated significance report generation

- **Infrastructure**
  - Single-command reproduction pipeline (`run_all.py`)
  - Professional Jupyter notebook for interactive experiments
  - REST API endpoint for model inference (FastAPI)
  - Docker containerization support
  - GitHub Actions CI/CD pipeline
  - Comprehensive test suite (unit + integration)

- **Documentation**
  - Comprehensive README with quick start guide
  - LIMITATIONS.md with honest evaluation constraints
  - Paper artifacts (research question, abstract, related work)
  - Contributing guidelines
  - Professional project structure

### Testing
- Unit tests for preprocessing functions
- Leakage guard tests (no test-to-test message passing)
- Conversation edge correctness verification
- SMOTE isolation tests (train-only guarantee)
- End-to-end integration smoke test

### Known Limitations
1. CIC-IDS2017 Kaggle version has no real IPs or timestamps
2. CIC-IDS2017 contains 30-40% duplicate rows and ~10-15% label noise
3. CIC-IDS2017 uses 2011-era IRC bots, not modern C2 malware
4. CIC-IDS2017 Friday test set has 65% PortScan, zero WebAttack
5. Infiltration class excluded (n=36, insufficient samples)
6. Conversation graph requires real IP addresses
7. NeighborLoader introduces approximation error vs full-graph inference
8. Production deployment requires real-time conversation index maintenance

---

## [Unreleased]

### Planned
- Support for additional datasets (NSL-KDD, CICIDS2018)
- Additional GNN architectures (GCN, GraphSAINT)
- Hyperparameter optimization framework
- Real-time streaming inference pipeline
- Enhanced visualization dashboard
- Model explainability tools (GNNExplainer)

---

## Version History

- **1.0.0** (2026-04-24) - Initial release with full experimental pipeline
