"""
# UPGRADED v3 — reproducibility + ablation + significance
train.py  –  Step 4: Training Pipeline
───────────────────────────────────────
Trains both TrafficGNN and BaselineMLP on the pre-built graph splits,
with early stopping, LR scheduling, and class-imbalance weighting.

Usage
-----
    python src/train.py               # trains both GNN and MLP
    python src/train.py --model gnn   # GNN only
    python src/train.py --model mlp   # MLP only

Outputs
-------
    results/best_model_gnn.pt
    results/best_model_mlp.pt
    results/plots/training_curves_gnn.png
    results/plots/training_curves_mlp.png
    results/train_history_gnn.joblib
    results/train_history_mlp.joblib
"""

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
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

# ── Reproducibility (v3 – full determinism) ──────────────────────────────────
import os, random
SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ─────────────────────────────────────────────────────────────────────────────

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
SPLITS_DIR  = BASE_DIR / "data" / "splits"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR   = RESULTS_DIR / "plots"
MODELS_DIR  = RESULTS_DIR / "models"   # UPGRADED v3: seed-stamped checkpoints
RUNS_DIR    = RESULTS_DIR / "runs"     # UPGRADED v3: per-run JSON metrics
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyper-parameters ───────────────────────────────────────────────────────────
MAX_EPOCHS    = 100
BATCH_SIZE    = 512
LR            = 1e-3
WEIGHT_DECAY  = 1e-4
ES_PATIENCE   = 10   # early-stopping patience
LR_PATIENCE   = 5    # ReduceLROnPlateau patience
LR_FACTOR     = 0.5
NUM_CLASSES   = 6


# ── Helpers ────────────────────────────────────────────────────────────────────

def compute_class_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for NLLLoss.

    Parameters
    ----------
    y           : LongTensor  Label vector.
    num_classes : int

    Returns
    -------
    torch.Tensor  Normalised weight vector of shape [num_classes].
    """
    counts  = torch.bincount(y, minlength=num_classes).float()
    counts  = counts.clamp(min=1)          # avoid division by zero
    weights = 1.0 / counts
    weights = weights / weights.sum()      # normalise
    return weights


def make_dataloaders(train_data: Data, val_data: Data) -> tuple:
    """Wrap PyG Data objects in DataLoaders.

    Parameters
    ----------
    train_data : Data  Training graph.
    val_data   : Data  Validation graph.

    Returns
    -------
    (train_loader, val_loader)
    """
    train_loader = DataLoader([train_data], batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader([val_data],   batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Run one training epoch.

    Parameters
    ----------
    model     : nn.Module
    loader    : DataLoader
    optimizer : Optimizer
    criterion : loss function

    Returns
    -------
    float  Mean training loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    total_nodes = 0
    for batch in loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        # UPGRADED v2: pass edge_weight (conversation-time weights) to model
        ew   = getattr(batch, "edge_weight", None)
        out  = model(batch.x, batch.edge_index, edge_weight=ew)
        loss = criterion(out, batch.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss  += loss.item() * batch.num_nodes
        total_nodes += batch.num_nodes
    return total_loss / max(total_nodes, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple:
    """Evaluate model on a data loader.

    Parameters
    ----------
    model     : nn.Module
    loader    : DataLoader
    criterion : loss function

    Returns
    -------
    (val_loss, accuracy, f1_macro)
    """
    model.eval()
    total_loss, total_nodes = 0.0, 0
    all_preds, all_labels   = [], []

    for batch in loader:
        batch = batch.to(DEVICE)
        # UPGRADED v2: pass edge_weight to model for consistent evaluation
        ew    = getattr(batch, "edge_weight", None)
        out   = model(batch.x, batch.edge_index, edge_weight=ew)
        loss  = criterion(out, batch.y)
        preds = out.argmax(dim=1)
        total_loss  += loss.item() * batch.num_nodes
        total_nodes += batch.num_nodes
        all_preds.append(preds.cpu())
        all_labels.append(batch.y.cpu())

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    acc        = (all_preds == all_labels).mean()
    f1         = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / max(total_nodes, 1), float(acc), float(f1)


def plot_curves(history: dict, model_type: str, save_path: Path) -> None:
    """Plot and save training / validation loss and F1 curves.

    Parameters
    ----------
    history    : dict  Keys: train_loss, val_loss, val_acc, val_f1.
    model_type : str   'gnn' or 'mlp' (used in title).
    save_path  : Path
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_type.upper()} Training Curves", fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#4C72B0")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="#DD8452")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("NLL Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy + F1
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", color="#55A868")
    axes[1].plot(epochs, history["val_f1"],  label="Val F1 (macro)", color="#C44E52")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves → %s", save_path)


# ── Training loop ──────────────────────────────────────────────────────────────

def train_model(model_type: str, seed: int = SEED) -> dict:
    """Full training loop for *model_type* ('gnn' or 'mlp').

    Parameters
    ----------
    model_type : str  'gnn' or 'mlp'.
    seed       : int  Random seed for this run (default SEED=42).

    Returns
    -------
    dict  Training history with keys train_loss, val_loss, val_acc, val_f1.
    """
    logger.info("── Training %s (seed=%d) ──", model_type.upper(), seed)

    # Override global seed for this run (UPGRADED v3)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Load splits
    train_data = torch.load(SPLITS_DIR / "train.pt", weights_only=False)
    val_data   = torch.load(SPLITS_DIR / "val.pt",   weights_only=False)

    num_features = train_data.x.size(1)
    logger.info(
        "Train: %d nodes | Val: %d nodes | Features: %d",
        train_data.num_nodes, val_data.num_nodes, num_features,
    )

    # Class weights for imbalance
    class_weights = compute_class_weights(train_data.y, NUM_CLASSES).to(DEVICE)
    logger.info("Class weights: %s", class_weights.cpu().numpy().round(4))

    # DataLoaders
    train_loader, val_loader = make_dataloaders(train_data, val_data)

    # Model, optimiser, loss, scheduler
    model     = get_model(model_type, num_features, NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.NLLLoss(weight=class_weights)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", patience=LR_PATIENCE, factor=LR_FACTOR
    )

    logger.info("Device: %s | Params: %d", DEVICE, sum(p.numel() for p in model.parameters()))

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_loss   = float("inf")
    es_counter      = 0
    # UPGRADED v3: seed-stamped checkpoint path
    best_model_path = MODELS_DIR / f"best_model_{model_type}_seed{seed}.pt"

    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc, vl_f1 = evaluate(model, val_loader, criterion)
        scheduler.step(vl_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        history["val_f1"].append(vl_f1)

        logger.info(
            "Ep %03d | tr_loss=%.4f  vl_loss=%.4f  "
            "vl_acc=%.4f  vl_f1=%.4f",
            epoch, tr_loss, vl_loss, vl_acc, vl_f1,
        )

        # Save best model
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            es_counter    = 0
            torch.save(model.state_dict(), best_model_path)
            logger.info("  ✓ New best model saved (val_loss=%.4f)", vl_loss)
        else:
            es_counter += 1
            if es_counter >= ES_PATIENCE:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    elapsed = time.time() - t0
    logger.info("Training complete in %.1f s | Best val_loss=%.4f", elapsed, best_val_loss)

    # Plot curves
    plot_curves(history, model_type, PLOTS_DIR / f"training_curves_{model_type}_seed{seed}.png")

    # Save history
    hist_path = RESULTS_DIR / f"train_history_{model_type}_seed{seed}.joblib"
    joblib.dump(history, hist_path)
    logger.info("History saved → %s", hist_path)

    # UPGRADED v3: save per-run JSON metrics for significance testing
    best_f1 = max(history["val_f1"]) if history["val_f1"] else 0.0
    run_metrics = {
        "model":                   model_type,
        "seed":                    seed,
        "overall_f1":              round(best_f1, 6),
        "bot_f1":                  None,     # filled by evaluate.py
        "infiltration_f1":         None,     # filled by evaluate.py
        "accuracy":                round(max(history["val_acc"]), 6) if history["val_acc"] else None,
        "training_time_seconds":   round(elapsed, 2),
    }
    run_path = RUNS_DIR / f"{model_type}_seed{seed}_metrics.json"
    with open(run_path, "w", encoding="utf-8") as fh:
        json.dump(run_metrics, fh, indent=2)
    logger.info("Run metrics saved → %s", run_path)

    return history


# ── Entry point ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GNN / MLP on traffic graph.")
    # Legacy --model flag kept for backward compat
    parser.add_argument(
        "--model",
        choices=["gnn", "mlp", "both"],
        default="both",
        help="Which model to train (default: both). Use --model_type for single-model runs.",
    )
    # UPGRADED v3: individual model + seed flags
    parser.add_argument(
        "--model_type",
        choices=["gnn", "mlp", "rf"],
        default=None,
        help="Train a single model type. Overrides --model when set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for this training run (default: 42).",
    )
    args = parser.parse_args()

    run_seed = args.seed

    # Determine which models to run
    if args.model_type is not None:
        # Single-model mode (used by run_all_seeds.sh)
        models_to_run = [args.model_type]
    elif args.model == "both":
        models_to_run = ["gnn", "mlp"]
    else:
        models_to_run = [args.model]

    for mt in models_to_run:
        if mt == "rf":
            # Random Forest trained in evaluate.py's generate_comparison_narrative;
            # here we just create a placeholder JSON so run_all_seeds.sh succeeds.
            from sklearn.ensemble import RandomForestClassifier
            import joblib as _jl

            train_data = torch.load(SPLITS_DIR / "train.pt", weights_only=False)
            test_data  = torch.load(SPLITS_DIR / "test.pt",  weights_only=False)
            random.seed(run_seed); np.random.seed(run_seed)
            rf = RandomForestClassifier(n_estimators=100, random_state=run_seed,
                                        n_jobs=-1, class_weight="balanced")
            t0_rf = time.time()
            rf.fit(train_data.x.numpy(), train_data.y.numpy())
            elapsed_rf = time.time() - t0_rf
            rf_preds = rf.predict(test_data.x.numpy())
            from sklearn.metrics import f1_score as _f1
            run_metrics_rf = {
                "model":                  "rf",
                "seed":                   run_seed,
                "overall_f1":             round(float(_f1(test_data.y.numpy(), rf_preds,
                                                          average="macro", zero_division=0)), 6),
                "bot_f1":                 round(float(_f1(test_data.y.numpy() == 3,
                                                          rf_preds == 3, average="binary",
                                                          zero_division=0)), 6),
                "infiltration_f1":        round(float(_f1(test_data.y.numpy() == 5,
                                                          rf_preds == 5, average="binary",
                                                          zero_division=0)), 6),
                "accuracy":               round(float((rf_preds == test_data.y.numpy()).mean()), 6),
                "training_time_seconds":  round(elapsed_rf, 2),
            }
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            rf_path = RUNS_DIR / f"rf_seed{run_seed}_metrics.json"
            with open(rf_path, "w", encoding="utf-8") as fh:
                json.dump(run_metrics_rf, fh, indent=2)
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            _jl.dump(rf, MODELS_DIR / f"best_model_rf_seed{run_seed}.joblib")
            logger.info("RF metrics saved → %s", rf_path)
        else:
            train_model(mt, seed=run_seed)

    logger.info("✅  Training complete (seed=%d).", run_seed)
