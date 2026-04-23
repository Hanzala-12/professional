"""
config.py -- Central path configuration for all scripts.
Import this in every script to ensure consistent file paths.
"""
from pathlib import Path

# Project root = parent of src/
ROOT = Path(__file__).parent.parent

# Data paths
RAW_DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
FLOW_METADATA_PATH = PROCESSED_DATA_DIR / "flow_metadata.csv"
CLEAN_FLOWS_PATH = PROCESSED_DATA_DIR / "clean_flows.csv"


# Split paths (parameterized by window size)
def get_split_paths(window_size: int = 30):
    suffix = f"_w{window_size}"
    return {
        "train": SPLITS_DIR / f"train{suffix}.pt",
        "val": SPLITS_DIR / f"val{suffix}.pt",
        "test": SPLITS_DIR / f"test{suffix}.pt",
    }


# Model paths (parameterized by model type + seed)
MODELS_DIR = ROOT / "results" / "models"


def get_model_path(model_type: str = "gnn", seed: int = 42):
    return MODELS_DIR / f"best_model_{model_type}_seed{seed}.pt"


def get_default_model_path():
    """Default model used by predict.py and evaluate.py."""
    return get_model_path(model_type="gnn", seed=42)


# Results paths
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "results" / "runs"
PLOTS_DIR = ROOT / "results" / "plots"
METRICS_PATH = RESULTS_DIR / "metrics.txt"
SIGNIFICANCE_PATH = RESULTS_DIR / "significance_report.txt"
ABLATION_PATH = RESULTS_DIR / "ablation_window_sizes.csv"

# Preprocessing artifacts
SCALER_PATH = PROCESSED_DATA_DIR / "scaler.joblib"
ENCODER_PATH = PROCESSED_DATA_DIR / "label_encoder.joblib"
FEATURE_NAMES_PATH = PROCESSED_DATA_DIR / "feature_names.joblib"

# Ensure all output directories exist
for d in [PROCESSED_DATA_DIR, SPLITS_DIR, MODELS_DIR, RUNS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
