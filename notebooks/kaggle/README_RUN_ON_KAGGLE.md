Quick run instructions for Kaggle

Prereqs:
- Enable GPU in the Kaggle Notebook settings (T4 is fine).
- This notebook expects the repository files to be present in `/kaggle/working` (the default when you upload the repo as a dataset or use "Add data" -> GitHub repo). The Project Setup cell will use `/kaggle/working/src/` by default and fall back to a legacy input path if provided.

Steps (quick smoke run):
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

3) Run Project Setup cell (it will ensure `/kaggle/working/data/...` directories exist and expose the repository `src/` on `PYTHONPATH`).

4) Quick build + tiny train + evaluate (run in cells or as shell commands):

```bash
PYTHONPATH=/kaggle/working python src/graph_builder.py --window_size 30 --split_mode time --skip_ablation
PYTHONPATH=/kaggle/working python src/train.py --model_type gnn --seed 42 --split_mode time --window_size 30 --max_epochs 5
PYTHONPATH=/kaggle/working python src/evaluate.py --model_type gnn --seed 42 --split_mode time --window_size 30 --tsne_samples 200
```

Notes / checks before running full experiments:
- Verify the encoder at `/kaggle/working/data/processed/label_encoder.joblib` exists and contains `class_names`. If it contains 6 classes (includes Infiltration), decide whether to drop that class or update `config.NUM_CLASSES` consistently. The code prefers the encoder when present.
- Use `--max_epochs 5` for quick smoke runs; remove or increase for full experiments.
- If `torch-geometric` installation fails due to CUDA mismatch, use Kaggle's curated PyTorch + PyG wheel instructions matching the kernel CUDA runtime.

Full runs:
- Use `src/run_experiments.py` (created by the notebook) to launch all models and seeds. Estimate: ~2–3 hours on a T4 for all models x 5 seeds.

If you want, I can also add a short CI-style smoke script that runs the quick commands above and asserts presence of `/kaggle/working/data/processed/label_encoder.joblib` and the split files. Let me know.