"""
Central project configuration and filesystem paths.
Supports two datasets:
  cicids2017  — CIC-IDS 2017 (Kaggle; no real IPs/timestamps; legacy)
  unsw_nb15   — UNSW-NB15 (real IPs, real timestamps, real conversation graph)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARTIFACT_VERSION = "v1"

# ── CIC-IDS2017 (legacy) ─────────────────────────────────────────────────────
NUM_CLASSES = 5  # Infiltration excluded (n=36, insufficient for evaluation)
CLASS_NAMES = ["BENIGN", "DoS/DDoS", "PortScan", "Bot", "WebAttack"]

# ── UNSW-NB15 (10 classes: Normal + 9 attack families) ───────────────────────
UNSW_NUM_CLASSES = 10
UNSW_CLASS_NAMES = [
    "Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms",
]

SUPPORTED_DATASETS = ("cicids2017", "unsw_nb15")
SUPPORTED_SPLIT_MODES = ("random", "time", "host")
SKLEARN_MODEL_TYPES = {"rf", "xgboost", "lightgbm"}
TORCH_MODEL_TYPES = {"gnn", "egraphsage", "mlp", "cnn1d", "tabtransformer"}
ALL_MODEL_TYPES = tuple(sorted(SKLEARN_MODEL_TYPES | TORCH_MODEL_TYPES))

# ── CIC-IDS2017 data paths (legacy) ─────────────────────────────────────────
RAW_DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
FLOW_METADATA_PATH = PROCESSED_DATA_DIR / "flow_metadata.csv"
CLEAN_FLOWS_PATH = PROCESSED_DATA_DIR / "clean_flows.csv"
SCALER_PATH = PROCESSED_DATA_DIR / "scaler.joblib"
ENCODER_PATH = PROCESSED_DATA_DIR / "label_encoder.joblib"
FEATURE_NAMES_PATH = PROCESSED_DATA_DIR / "feature_names.joblib"

# ── UNSW-NB15 data paths ─────────────────────────────────────────────────────
RAW_DATA_DIR_UNSW = ROOT / "data" / "raw_unsw"
PROCESSED_DATA_DIR_UNSW = ROOT / "data" / "processed_unsw"
CLEAN_FLOWS_UNSW_PATH = PROCESSED_DATA_DIR_UNSW / "clean_flows_unsw.csv"
SCALER_UNSW_PATH = PROCESSED_DATA_DIR_UNSW / "scaler_unsw.joblib"
ENCODER_UNSW_PATH = PROCESSED_DATA_DIR_UNSW / "encoder_unsw.joblib"
FEATURE_NAMES_UNSW_PATH = PROCESSED_DATA_DIR_UNSW / "feature_names_unsw.joblib"
# Unified graph = single Data object with train/val/test masks
UNIFIED_GRAPH_UNSW_PATH = SPLITS_DIR / "unsw_unified_graph_time.pt"

# ── Shared result paths ───────────────────────────────────────────────────────
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
RUNS_DIR = RESULTS_DIR / "runs"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_PATH = RESULTS_DIR / "metrics.txt"
SIGNIFICANCE_PATH = RESULTS_DIR / "significance_report.txt"
ABLATION_PATH = RESULTS_DIR / "ablation_window_sizes.csv"


def _validate_split_mode(split_mode: str) -> str:
    mode = (split_mode or "random").lower().strip()
    if mode not in SUPPORTED_SPLIT_MODES:
        allowed = ", ".join(SUPPORTED_SPLIT_MODES)
        raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected one of: {allowed}")
    return mode


def get_split_paths(window_size: int = 30, split_mode: str = "random") -> dict[str, Path]:
    """Return train/val/test split paths for a given split mode and window size."""
    mode = _validate_split_mode(split_mode)
    mode_suffix = "" if mode == "random" else f"_{mode}"
    suffix = f"{mode_suffix}_w{int(window_size)}"
    return {
        "train": SPLITS_DIR / f"train{suffix}.pt",
        "val": SPLITS_DIR / f"val{suffix}.pt",
        "test": SPLITS_DIR / f"test{suffix}.pt",
    }


def _model_extension(model_type: str) -> str:
    return ".joblib" if model_type in SKLEARN_MODEL_TYPES else ".pt"


def get_model_path(model_type: str = "gnn", seed: int = 42, version: str = ARTIFACT_VERSION) -> Path:
    """Return a versioned model artifact path for the selected model and seed."""
    model_type = model_type.lower().strip()
    ext = _model_extension(model_type)
    return MODELS_DIR / f"{version}_best_model_{model_type}_seed{int(seed)}{ext}"


def get_model_manifest_path(model_type: str = "gnn", seed: int = 42, version: str = ARTIFACT_VERSION) -> Path:
    """Return path to model metadata manifest used by inference contract validation."""
    model_type = model_type.lower().strip()
    return MODELS_DIR / f"{version}_manifest_{model_type}_seed{int(seed)}.json"


def get_default_model_path() -> Path:
    """Default model used by prediction and evaluation scripts."""
    return get_model_path(model_type="gnn", seed=42)


def get_run_metrics_path(
    model_type: str,
    seed: int,
    split_mode: str = "random",
    window_size: int = 30,
) -> Path:
    """Return run metrics path, parameterized by split settings for reproducible comparisons."""
    mode = _validate_split_mode(split_mode)
    return RUNS_DIR / f"{model_type}_seed{int(seed)}_{mode}_w{int(window_size)}.json"


for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR_UNSW,
    PROCESSED_DATA_DIR_UNSW,
    SPLITS_DIR,
    MODELS_DIR,
    RUNS_DIR,
    PLOTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


def get_dataset_config(dataset: str) -> dict:
    """Return dataset-specific constants as a single dict.

    Parameters
    ----------
    dataset : str
        'cicids2017' or 'unsw_nb15'
    """
    dataset = dataset.lower().strip()
    if dataset == "unsw_nb15":
        return {
            "num_classes": UNSW_NUM_CLASSES,
            "class_names": UNSW_CLASS_NAMES,
            "clean_flows_path": CLEAN_FLOWS_UNSW_PATH,
            "scaler_path": SCALER_UNSW_PATH,
            "encoder_path": ENCODER_UNSW_PATH,
            "feature_names_path": FEATURE_NAMES_UNSW_PATH,
            "unified_graph_path": UNIFIED_GRAPH_UNSW_PATH,
        }
    if dataset == "cicids2017":
        return {
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "clean_flows_path": CLEAN_FLOWS_PATH,
            "scaler_path": SCALER_PATH,
            "encoder_path": ENCODER_PATH,
            "feature_names_path": FEATURE_NAMES_PATH,
            "unified_graph_path": None,
        }
    raise ValueError(f"Unknown dataset '{dataset}'. Choose: {SUPPORTED_DATASETS}")
