# Running the Notebook — Local or Kaggle

This notebook is **environment-aware**: it auto-detects whether it's running on Kaggle or locally, and adjusts paths automatically.

## Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.lock.txt

# 2. Download CIC-IDS2017 dataset to data/raw/MachineLearningCVE/

# 3. Launch notebook
jupyter notebook notebooks/kaggle/encrypted_traffic_gnn_kaggle_experiments.ipynb
```

The notebook will detect your local environment and use `Path.cwd()` as the working directory.

---

## Quick Start (Kaggle)

Prereqs:
- Enable GPU in the Kaggle Notebook settings (T4 is fine).
- Upload this repository as a dataset or use "Add data" -> GitHub repo.

Steps:
1) Install deps (run in a notebook cell):

```bash
!pip install -q kagglehub torch-geometric imbalanced-learn scikit-learn xgboost lightgbm joblib fastapi uvicorn
```

2) Download CIC-IDS2017 via `kagglehub` (notebook cell):

```python
import kagglehub
data_path = kagglehub.dataset_download("mdalamintalukder/cicids2017")
print(data_path)
```

3) Run the notebook cells sequentially. The notebook auto-detects `/kaggle/working` and sets up paths correctly.

---

## Notebook Workflow

The notebook runs the full pipeline interactively:

1. **Environment Setup** — GPU check, dependency installation
2. **Data Acquisition** — Auto-detects local data or downloads from Kaggle
3. **Project Setup** — PYTHONPATH, output directories
4. **Preprocessing** — CSV loading, label encoding, feature scaling
5. **Graph Construction** — Time-based split, k-NN edges, SMOTE on train only
6. **Smoke Test** — Single GNN train + evaluate to validate pipeline
7. **k-NN Ablation** — Baseline comparison against GNN
8. **Full Experiments** — All 7 models × 5 seeds via `src/run_experiments.py`
9. **Significance Report** — Welch t-tests, 95% CIs
10. **Window Size Ablation** — Edge window sensitivity analysis

---

## Important Notes

- **The notebook uses existing `src/` files directly** — it does not copy or overwrite them.
- **Use `--max_epochs 5`** for quick smoke runs; remove or increase for full experiments.
- **Verify the encoder** at `data/processed/label_encoder.joblib` exists and contains `class_names`.
- If `torch-geometric` installation fails due to CUDA mismatch, use PyTorch + PyG wheels matching your CUDA runtime.

## Full Runs

```bash
# Via the notebook: run Cell 8 (Full Experiment)
# Or from command line:
python src/run_experiments.py \
  --models gnn,mlp,rf,xgboost,lightgbm,cnn1d,tabtransformer \
  --seeds 42,43,44,45,46 \
  --split_mode time \
  --window_size 30
```

Runtime estimate: ~2–3 hours on a T4 GPU for all models × 5 seeds.
