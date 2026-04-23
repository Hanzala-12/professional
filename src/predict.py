"""
predict.py  –  Step 9: Single-Sample Inference Demo
─────────────────────────────────────────────────────
Loads the trained GNN model and runs inference on a single
new flow provided as a feature vector (CSV row or JSON dict).

Usage
-----
    # From a CSV row (first row of a CSV file):
    python src/predict.py --csv path/to/sample.csv

    # Interactive demo using a random test-set sample:
    python src/predict.py --demo

Output
------
    Prints predicted class, confidence scores per class,
    and inference latency.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    FEATURE_NAMES_PATH,
    SCALER_PATH,
    get_default_model_path,
    get_model_path,
    get_split_paths,
)
from model import get_model

# UPGRADED v3 — reproducibility + ablation + significance
# ── Reproducibility ──────────────────────
import os, random
SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ─────────────────────────────────────────

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {
    0: "BENIGN",
    1: "DoS/DDoS",
    2: "PortScan",
    3: "Bot",
    4: "WebAttack/BruteForce",
    5: "Infiltration",
}


# ── Model loader ───────────────────────────────────────────────────────────────

def load_model(model_type: str = "gnn", num_features: int = 54) -> torch.nn.Module:
    """Load a trained model from checkpoint.

    Parameters
    ----------
    model_type   : str  'gnn' (default) or 'mlp'.
    num_features : int  Number of input features.

    Returns
    -------
    nn.Module  Model in eval mode on the appropriate device.
    """
    model_path = (
        get_default_model_path()
        if model_type == "gnn"
        else get_model_path(model_type=model_type, seed=42)
    )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Run train.py first with --model_type {model_type} --seed 42"
        )
    model = get_model(model_type, num_features, num_classes=6)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    logger.info("Loaded %s checkpoint from %s", model_type.upper(), model_path)
    return model


# ── Feature preparation ────────────────────────────────────────────────────────

def prepare_features(raw_features: dict, feature_names: list, scaler) -> torch.Tensor:
    """Scale and tensorise a raw feature dictionary.

    Parameters
    ----------
    raw_features  : dict   {feature_name: raw_value, ...}
    feature_names : list   Ordered list of expected feature names.
    scaler        : StandardScaler  Fitted scaler from preprocessing.

    Returns
    -------
    torch.FloatTensor  Shape [1, num_features].
    """
    row = np.array(
        [float(raw_features.get(f, 0.0)) for f in feature_names],
        dtype=np.float32,
    ).reshape(1, -1)
    row = np.where(np.isfinite(row), row, 0.0)
    row_scaled = scaler.transform(row).astype(np.float32)
    return torch.tensor(row_scaled, dtype=torch.float)


# ── Inference ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(
    x: torch.Tensor,
    model: torch.nn.Module,
    model_type: str = "gnn",
) -> dict:
    """Run single-sample inference.

    For GNN, a self-loop edge is added so the single node can still
    pass through GAT convolutions without error.

    Parameters
    ----------
    x          : FloatTensor [1, F]
    model      : nn.Module
    model_type : str

    Returns
    -------
    dict  {predicted_class, class_name, confidence, all_scores, latency_ms}
    """
    x = x.to(DEVICE)
    # Self-loop so GAT has at least one edge
    edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=DEVICE)

    t0     = time.perf_counter()
    logits = model(x, edge_index)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    probs     = torch.exp(logits).cpu().squeeze().numpy()
    pred_cls  = int(probs.argmax())

    return {
        "predicted_class": pred_cls,
        "class_name":      CLASS_NAMES[pred_cls],
        "confidence":      float(probs[pred_cls]),
        "all_scores":      {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
        "latency_ms":      elapsed_ms,
    }


def print_result(result: dict) -> None:
    """Pretty-print a prediction result.

    Parameters
    ----------
    result : dict  Output of predict().
    """
    print("\n" + "=" * 50)
    print(f"  PREDICTION:  {result['class_name']}")
    print(f"  CONFIDENCE:  {result['confidence']:.2%}")
    print(f"  LATENCY:     {result['latency_ms']:.3f} ms")
    print("-" * 50)
    print("  Class probabilities:")
    for cls, score in sorted(result["all_scores"].items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 30)
        print(f"    {cls:<24} {score:.4f}  {bar}")
    print("=" * 50 + "\n")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    """CLI entry point for single-sample inference."""
    parser = argparse.ArgumentParser(
        description="Run single-flow malware classification inference."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to a CSV file; the first data row is used as input.",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="JSON string of feature dict, e.g. '{\"Flow Duration\": 100, ...}'",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use a random sample from the test split for a demo run.",
    )
    parser.add_argument(
        "--model",
        choices=["gnn", "mlp"],
        default="gnn",
        help="Which model to use (default: gnn).",
    )
    args = parser.parse_args()

    # Load artefacts
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    scaler        = joblib.load(SCALER_PATH)
    model         = load_model(args.model, num_features=len(feature_names))
    split_paths = get_split_paths(window_size=30)

    if args.demo:
        # Pull a random sample from the test split
        test_data  = torch.load(split_paths["test"], weights_only=False)
        idx        = int(torch.randint(0, test_data.x.size(0), (1,)).item())
        x_raw      = test_data.x[idx].unsqueeze(0)
        true_label = int(test_data.y[idx].item())
        logger.info("Demo – using test node %d (true label: %s)", idx, CLASS_NAMES[true_label])
        result = predict(x_raw, model, args.model)
        result["true_label"] = CLASS_NAMES[true_label]
        print_result(result)

    elif args.csv:
        df  = pd.read_csv(args.csv, nrows=1)
        df.columns = df.columns.str.strip()
        raw = df.iloc[0].to_dict()
        x   = prepare_features(raw, feature_names, scaler)
        result = predict(x, model, args.model)
        print_result(result)

    elif args.json:
        raw    = json.loads(args.json)
        x      = prepare_features(raw, feature_names, scaler)
        result = predict(x, model, args.model)
        print_result(result)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
