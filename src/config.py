"""
Central project configuration and filesystem paths.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARTIFACT_VERSION = "v1"
NUM_CLASSES = 5  # Infiltration excluded (n=36, insufficient for evaluation)
CLASS_NAMES = ["BENIGN", "DoS/DDoS", "PortScan", "Bot", "WebAttack"]
SUPPORTED_SPLIT_MODES = ("random", "time", "host")
SKLEARN_MODEL_TYPES = {"rf", "xgboost", "lightgbm"}
TORCH_MODEL_TYPES = {"gnn", "mlp", "cnn1d", "tabtransformer"}
ALL_MODEL_TYPES = tuple(sorted(SKLEARN_MODEL_TYPES | TORCH_MODEL_TYPES))

# Data paths
RAW_DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
FLOW_METADATA_PATH = PROCESSED_DATA_DIR / "flow_metadata.csv"
CLEAN_FLOWS_PATH = PROCESSED_DATA_DIR / "clean_flows.csv"

# Result and artifact paths
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
RUNS_DIR = RESULTS_DIR / "runs"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_PATH = RESULTS_DIR / "metrics.txt"
SIGNIFICANCE_PATH = RESULTS_DIR / "significance_report.txt"
ABLATION_PATH = RESULTS_DIR / "ablation_window_sizes.csv"

# Preprocessing artifacts
SCALER_PATH = PROCESSED_DATA_DIR / "scaler.joblib"
ENCODER_PATH = PROCESSED_DATA_DIR / "label_encoder.joblib"
FEATURE_NAMES_PATH = PROCESSED_DATA_DIR / "feature_names.joblib"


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
    SPLITS_DIR,
    MODELS_DIR,
    RUNS_DIR,
    PLOTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
