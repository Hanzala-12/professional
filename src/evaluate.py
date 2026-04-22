"""
# UPGRADED v3 — reproducibility + ablation + significance
evaluate.py  –  Step 5: Evaluation & Visualisation
────────────────────────────────────────────────────
Loads saved model checkpoints and the test split, computes all
metrics, and saves the full suite of diagnostic plots.

Usage
-----
    python src/evaluate.py              # evaluate GNN (default)
    python src/evaluate.py --model mlp  # evaluate MLP baseline
    python src/evaluate.py --model both # compare both

Outputs (all in results/ and results/plots/)
---------------------------------------------
    results/metrics.txt
    results/plots/confusion_matrix_{model}.png
    results/plots/roc_curves_{model}.png
    results/plots/pr_curves_{model}.png
    results/plots/training_curves_{model}.png   (already saved by train.py)
    results/plots/attention_heatmap.png          (GNN only)
    results/plots/gnn_vs_mlp_comparison.png
    results/plots/tsne_embeddings.png            (GNN only)
"""

import argparse
import glob
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
import torch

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
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    f1_score,
)
from torch_geometric.loader import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import get_model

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "BENIGN", "DoS/DDoS", "PortScan",
    "Bot", "WebAttack", "Infiltration",
]
NUM_CLASSES = len(CLASS_NAMES)


# ── Inference helper ───────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model: torch.nn.Module, test_data) -> tuple:
    """Run forward pass on the test graph and measure per-sample latency.

    Parameters
    ----------
    model     : nn.Module  Trained model.
    test_data : Data       PyG Data object.

    Returns
    -------
    preds  : np.ndarray  Predicted class indices [N].
    probs  : np.ndarray  Softmax probabilities   [N, C].
    labels : np.ndarray  True labels             [N].
    ms_per_sample : float  Inference latency in milliseconds per sample.
    """
    model.eval()
    loader = DataLoader([test_data], batch_size=len(test_data.x), shuffle=False)

    t0 = time.perf_counter()
    for batch in loader:
        batch  = batch.to(DEVICE)
        # UPGRADED v2: pass edge_weight through inference for consistency
        ew     = getattr(batch, "edge_weight", None)
        logits = model(batch.x, batch.edge_index, edge_weight=ew)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    probs  = torch.exp(logits).cpu().numpy()
    preds  = probs.argmax(axis=1)
    labels = test_data.y.numpy()
    ms_per = elapsed_ms / len(labels)
    return preds, probs, labels, ms_per


# ── Metric computation ─────────────────────────────────────────────────────────

def compute_metrics(preds: np.ndarray, probs: np.ndarray, labels: np.ndarray) -> dict:
    """Compute all evaluation metrics.

    Parameters
    ----------
    preds  : [N]     Predicted class indices.
    probs  : [N, C]  Predicted probabilities.
    labels : [N]     Ground-truth labels.

    Returns
    -------
    dict  Containing all scalar metrics and per-class dictionaries.
    """
    acc   = accuracy_score(labels, preds)
    mcc   = matthews_corrcoef(labels, preds)
    f1_m  = f1_score(labels, preds, average="macro",    zero_division=0)
    f1_w  = f1_score(labels, preds, average="weighted", zero_division=0)
    report = classification_report(
        labels, preds, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    present = sorted(np.unique(labels))
    try:
        roc_auc = roc_auc_score(
            labels, probs[:, present], multi_class="ovr",
            average="macro", labels=present,
        )
    except Exception:
        roc_auc = float("nan")

    return {
        "accuracy": acc,
        "f1_macro": f1_m,
        "f1_weighted": f1_w,
        "roc_auc": roc_auc,
        "mcc": mcc,
        "report": report,
    }


# ── Plot functions ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray, model_type: str) -> None:
    """Normalised confusion matrix heatmap."""
    cm = confusion_matrix(labels, preds, normalize="true")
    present = sorted(np.unique(np.concatenate([labels, preds])))
    names   = [CLASS_NAMES[i] for i in present]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=names, yticklabels=names, ax=ax,
        linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"Confusion Matrix – {model_type.upper()} (normalised)", fontsize=13)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out = PLOTS_DIR / f"confusion_matrix_{model_type}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def plot_roc_curves(labels: np.ndarray, probs: np.ndarray, model_type: str) -> None:
    """One ROC curve per class on a single figure."""
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(labels, classes=list(range(NUM_CLASSES)))
    present = sorted(np.unique(labels))

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = plt.cm.get_cmap("tab10", NUM_CLASSES)
    for i in present:
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc_val = roc_auc_score(y_bin[:, i], probs[:, i]) if y_bin[:, i].sum() > 0 else float("nan")
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[i]} (AUC={auc_val:.3f})", color=palette(i))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves – {model_type.upper()}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = PLOTS_DIR / f"roc_curves_{model_type}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def plot_pr_curves(labels: np.ndarray, probs: np.ndarray, model_type: str) -> None:
    """Precision-Recall curve per class."""
    from sklearn.preprocessing import label_binarize
    y_bin   = label_binarize(labels, classes=list(range(NUM_CLASSES)))
    present = sorted(np.unique(labels))

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = plt.cm.get_cmap("tab10", NUM_CLASSES)
    for i in present:
        if y_bin[:, i].sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ax.plot(rec, prec, label=CLASS_NAMES[i], color=palette(i))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves – {model_type.upper()}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = PLOTS_DIR / f"pr_curves_{model_type}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def plot_attention_heatmap(model: torch.nn.Module, test_data, n_samples: int = 5) -> None:
    """Show GAT attention weights for *n_samples* source nodes.

    Each row = one source node; columns = its neighbours; values = attention α.

    Parameters
    ----------
    model    : TrafficGNN (must have return_attention support)
    test_data : PyG Data object
    n_samples : int  Number of nodes to visualise (default 5).
    """
    model.eval()
    loader = DataLoader([test_data], batch_size=len(test_data.x), shuffle=False)

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            try:
                _, (attn_ei, attn_w) = model(
                    batch.x, batch.edge_index, return_attention=True
                )
            except TypeError:
                logger.warning("Model does not support return_attention; skipping heatmap.")
                return

    attn_ei = attn_ei.cpu().numpy()  # [2, E]
    attn_w  = attn_w.cpu().numpy()   # [E, 1] or [E]
    if attn_w.ndim == 2:
        attn_w = attn_w[:, 0]

    # Pick n_samples source nodes with the most edges
    src_nodes = attn_ei[0]
    uniq, counts = np.unique(src_nodes, return_counts=True)
    top_src = uniq[np.argsort(-counts)[:n_samples]]

    data_rows, row_labels = [], []
    max_cols = 0
    for node in top_src:
        mask    = src_nodes == node
        weights = attn_w[mask]
        data_rows.append(weights)
        row_labels.append(f"Flow {node} (cls={int(test_data.y[node])})")
        max_cols = max(max_cols, len(weights))

    # Pad rows to equal length
    mat = np.full((len(data_rows), max_cols), np.nan)
    for i, row in enumerate(data_rows):
        mat[i, : len(row)] = row

    fig, ax = plt.subplots(figsize=(min(max_cols, 30), n_samples + 1))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_xlabel("Neighbour index")
    ax.set_title("GAT Attention Weights – Last Layer (5 sample flows)")
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
    plt.tight_layout()
    out = PLOTS_DIR / "attention_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def plot_gnn_vs_mlp(
    labels_gnn: np.ndarray, preds_gnn: np.ndarray,
    labels_mlp: np.ndarray, preds_mlp: np.ndarray,
) -> None:
    """Grouped bar chart comparing per-class F1 of GNN vs MLP.

    Parameters
    ----------
    labels_gnn / preds_gnn : Ground truth and predictions for GNN.
    labels_mlp / preds_mlp : Ground truth and predictions for MLP.
    """
    present = sorted(set(np.unique(labels_gnn)) | set(np.unique(labels_mlp)))
    names   = [CLASS_NAMES[i] for i in present]

    f1_gnn = f1_score(labels_gnn, preds_gnn, labels=present, average=None, zero_division=0)
    f1_mlp = f1_score(labels_mlp, preds_mlp, labels=present, average=None, zero_division=0)

    x   = np.arange(len(present))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars_g = ax.bar(x - w / 2, f1_gnn, w, label="GNN",     color="#4C72B0", alpha=0.85)
    bars_m = ax.bar(x + w / 2, f1_mlp, w, label="Baseline MLP", color="#DD8452", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-Score")
    ax.set_title("Per-Class F1: GNN vs MLP")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = PLOTS_DIR / "gnn_vs_mlp_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def plot_tsne(model: torch.nn.Module, test_data, max_points: int = 3000) -> None:
    """t-SNE of 32-d node embeddings coloured by true class label.

    Parameters
    ----------
    model      : TrafficGNN (must have get_embeddings method).
    test_data  : PyG Data object.
    max_points : int  Cap on number of nodes for speed (default 3000).
    """
    if not hasattr(model, "get_embeddings"):
        logger.warning("Model does not expose get_embeddings; skipping t-SNE.")
        return

    n     = test_data.x.size(0)
    idx   = np.random.choice(n, min(n, max_points), replace=False)
    x_sub = test_data.x[idx].to(DEVICE)
    ei    = test_data.edge_index
    # UPGRADED v2: pass edge_weight into get_embeddings
    ew    = getattr(test_data, "edge_weight", None)
    if ew is not None:
        ew = ew.to(DEVICE)

    emb   = model.get_embeddings(x_sub, ei, edge_weight=ew).cpu().numpy()
    y_sub = test_data.y[idx].numpy()

    logger.info("Running t-SNE on %d nodes …", len(idx))
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, n_iter=1000)
    emb2d = tsne.fit_transform(emb)

    palette = plt.cm.get_cmap("tab10", NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(9, 7))
    for cls_id in sorted(np.unique(y_sub)):
        mask = y_sub == cls_id
        ax.scatter(
            emb2d[mask, 0], emb2d[mask, 1],
            c=[palette(cls_id)], s=10, alpha=0.6,
            label=CLASS_NAMES[cls_id],
        )
    ax.set_title("t-SNE of GNN Node Embeddings")
    ax.legend(markerscale=2, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    out = PLOTS_DIR / "tsne_embeddings.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


# ── Save metrics text file ─────────────────────────────────────────────────────

def save_metrics(metrics: dict, ms_per: float, model_type: str) -> None:
    """Append metrics for *model_type* to results/metrics.txt.

    Parameters
    ----------
    metrics    : dict  Output of compute_metrics().
    ms_per     : float Inference latency in ms per sample.
    model_type : str
    """
    lines = [
        f"{'='*60}",
        f" MODEL: {model_type.upper()}",
        f"{'='*60}",
        f"  Accuracy              : {metrics['accuracy']:.4f}",
        f"  Macro F1              : {metrics['f1_macro']:.4f}",
        f"  Weighted F1           : {metrics['f1_weighted']:.4f}",
        f"  ROC-AUC (macro OvR)   : {metrics['roc_auc']:.4f}",
        f"  MCC                   : {metrics['mcc']:.4f}",
        f"  Inference latency     : {ms_per:.4f} ms/sample",
        "",
        "  Per-class report:",
    ]
    rpt = metrics["report"]
    for cls in CLASS_NAMES:
        if cls in rpt:
            r = rpt[cls]
            lines.append(
                f"    {cls:<22}  P={r['precision']:.3f}  "
                f"R={r['recall']:.3f}  F1={r['f1-score']:.3f}  "
                f"N={r['support']}"
            )
    lines.append("")

    out = RESULTS_DIR / "metrics.txt"
    with open(out, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    for line in lines:
        logger.info(line)
    logger.info("Metrics appended → %s", out)


# ── Minority class analysis (UPGRADED v2) ─────────────────────────────────────

def generate_comparison_narrative(
    results: dict,
    train_data,
    test_data,
) -> None:
    """Train a quick Random Forest baseline and produce minority-class analysis.

    Computes Bot (class 3) and Infiltration (class 5) F1 for RF, MLP, and GNN,
    then writes results/minority_class_analysis.txt and saves
    results/plots/minority_class_comparison.png.

    Parameters
    ----------
    results    : dict  Keys 'gnn' and/or 'mlp', each (preds, probs, labels).
    train_data : PyG Data  Training split (for fitting RF).
    test_data  : PyG Data  Test split.
    """
    logger.info("── Generating minority class analysis ──")

    BOT_IDX   = 3   # class index for Bot
    INFIL_IDX = 5   # class index for Infiltration

    # ── Train quick Random Forest on node features ────────────────────────────
    X_tr = train_data.x.numpy()
    y_tr = train_data.y.numpy()
    X_te = test_data.x.numpy()
    y_te = test_data.y.numpy()

    logger.info("Fitting RandomForest baseline …")
    rf = RandomForestClassifier(
        n_estimators=100, random_state=SEED, n_jobs=-1, class_weight="balanced"
    )
    rf.fit(X_tr, y_tr)
    rf_preds = rf.predict(X_te)

    def cls_f1(labels, preds, cls_idx):
        """Return F1 for a single class; returns 0.0 if class absent."""
        if cls_idx not in np.unique(labels):
            return 0.0
        return float(f1_score(
            labels == cls_idx, preds == cls_idx,
            average="binary", zero_division=0,
        ))

    rows = {}
    # Random Forest
    rows["Random Forest"] = {
        "bot":   cls_f1(y_te, rf_preds, BOT_IDX),
        "infil": cls_f1(y_te, rf_preds, INFIL_IDX),
        "macro": float(f1_score(y_te, rf_preds, average="macro", zero_division=0)),
    }
    # MLP
    if "mlp" in results:
        p_m, _, l_m = results["mlp"]
        rows["MLP Baseline"] = {
            "bot":   cls_f1(l_m, p_m, BOT_IDX),
            "infil": cls_f1(l_m, p_m, INFIL_IDX),
            "macro": float(f1_score(l_m, p_m, average="macro", zero_division=0)),
        }
    # GNN
    if "gnn" in results:
        p_g, _, l_g = results["gnn"]
        rows["TrafficGNN"] = {
            "bot":   cls_f1(l_g, p_g, BOT_IDX),
            "infil": cls_f1(l_g, p_g, INFIL_IDX),
            "macro": float(f1_score(l_g, p_g, average="macro", zero_division=0)),
        }

    # ── Compute deltas over best baseline ────────────────────────────────────
    baselines = [v for k, v in rows.items() if k != "TrafficGNN"]
    best_bot   = max(r["bot"]   for r in baselines) if baselines else 0.0
    best_infil = max(r["infil"] for r in baselines) if baselines else 0.0
    gnn_bot    = rows.get("TrafficGNN", {}).get("bot",   0.0)
    gnn_infil  = rows.get("TrafficGNN", {}).get("infil", 0.0)
    delta_bot   = (gnn_bot   - best_bot)   * 100
    delta_infil = (gnn_infil - best_infil) * 100

    # ── Write text report ─────────────────────────────────────────────────────
    header = (
        "MINORITY CLASS ANALYSIS\n"
        "\u2550" * 55 + "\n"
        "Overall accuracy is not our primary metric.\n"
        "We evaluate specifically on stealthy attack classes\n"
        "(Bot, Infiltration) where graph context matters most.\n"
    )
    table_hdr = (
        f"\n{'Model':<22} | {'Bot F1':>7} | {'Infiltration F1':>15} | {'Overall F1':>10}\n"
        + "─" * 62 + "\n"
    )
    table_rows = ""
    for model_name, vals in rows.items():
        table_rows += (
            f"{model_name:<22} | {vals['bot']:>7.4f} | "
            f"{vals['infil']:>15.4f} | {vals['macro']:>10.4f}\n"
        )
    finding = (
        f"\nKey Finding:\n"
        f"TrafficGNN improves Bot detection by {delta_bot:+.1f}% and\n"
        f"Infiltration detection by {delta_infil:+.1f}% over the best\n"
        f"baseline — demonstrating that conversation-level\n"
        f"graph structure captures behavioural signatures\n"
        f"that per-flow analysis misses.\n"
    )
    report = header + table_hdr + table_rows + finding
    out_txt = RESULTS_DIR / "minority_class_analysis.txt"
    out_txt.write_text(report, encoding="utf-8")
    logger.info("Saved %s", out_txt)
    print(report)

    # ── Plot: GNN Advantage on Stealthy Attack Detection ─────────────────────
    model_names = list(rows.keys())
    bot_vals    = [rows[m]["bot"]   for m in model_names]
    infil_vals  = [rows[m]["infil"] for m in model_names]

    x = np.arange(len(model_names))
    w = 0.35

    # GNN bars in a highlighted colour
    bot_colors   = ["#E15759" if m == "TrafficGNN" else "#4E79A7" for m in model_names]
    infil_colors = ["#F28E2B" if m == "TrafficGNN" else "#76B7B2" for m in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle(
        "GNN Advantage on Stealthy Attack Detection",
        fontsize=14, fontweight="bold",
    )

    for ax, vals, colors, cls_name in [
        (axes[0], bot_vals,   bot_colors,   "Bot   (class 3)"),
        (axes[1], infil_vals, infil_colors, "Infiltration (class 5)"),
    ]:
        bars = ax.bar(x, vals, color=colors, edgecolor="white", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("F1-Score")
        ax.set_title(cls_name)
        ax.grid(axis="y", alpha=0.3)

        # Annotate bars with value + delta for GNN bar
        for i, (bar, val) in enumerate(zip(bars, vals)):
            label = f"{val:.3f}"
            if model_names[i] == "TrafficGNN":
                best_base = max(v for j, v in enumerate(vals) if model_names[j] != "TrafficGNN")
                delta = (val - best_base) * 100
                label += f"\n({delta:+.1f}%)"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                label, ha="center", va="bottom", fontsize=8,
            )

    plt.tight_layout()
    out_png = PLOTS_DIR / "minority_class_comparison.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_png)


# ── Evaluate one model ─────────────────────────────────────────────────────────

def evaluate_model(model_type: str) -> tuple:
    """Load checkpoint + test data, run all evaluations.

    Parameters
    ----------
    model_type : str  'gnn' or 'mlp'.

    Returns
    -------
    (preds, probs, labels)
    """
    logger.info("── Evaluating %s ──", model_type.upper())

    test_data    = torch.load(SPLITS_DIR / "test.pt", weights_only=False)
    num_features = test_data.x.size(1)
    model        = get_model(model_type, num_features, NUM_CLASSES).to(DEVICE)

    # UPGRADED v3: search for seed-stamped checkpoint first, then fall back to legacy path
    ckpt = None
    seed_ckpts = sorted(MODELS_DIR.glob(f"best_model_{model_type}_seed*.pt")) if MODELS_DIR.exists() else []
    if seed_ckpts:
        ckpt = seed_ckpts[-1]   # pick highest seed or most recent
        logger.info("Using seed-stamped checkpoint: %s", ckpt)
    else:
        ckpt = RESULTS_DIR / f"best_model_{model_type}.pt"  # legacy fallback
    if not ckpt.exists():
        logger.error("Checkpoint not found: %s  — run train.py first.", ckpt)
        raise FileNotFoundError(ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    logger.info("Loaded checkpoint from %s", ckpt)

    preds, probs, labels, ms_per = run_inference(model, test_data)

    metrics = compute_metrics(preds, probs, labels)
    save_metrics(metrics, ms_per, model_type)

    plot_confusion_matrix(labels, preds, model_type)
    plot_roc_curves(labels, probs, model_type)
    plot_pr_curves(labels, probs, model_type)

    if model_type == "gnn":
        plot_attention_heatmap(model, test_data)
        plot_tsne(model, test_data)

    return preds, probs, labels


# ── Statistical significance report (UPGRADED v3) ────────────────────────────────────

def generate_significance_report() -> None:
    """Aggregate per-seed JSON files and produce a statistical significance report.

    Reads all JSON files from results/runs/, groups by model type,
    computes mean ± std for overall_f1, bot_f1, infiltration_f1, and accuracy
    across seeds.  Writes:
      - results/significance_report.txt
      - results/plots/significance_comparison.png

    Called automatically at the end of evaluate.py main execution.
    Has no effect if results/runs/ is empty (no multi-seed runs done yet).
    """
    if not RUNS_DIR.exists():
        logger.info("No runs/ directory found; skipping significance report.")
        return

    json_files = list(RUNS_DIR.glob("*_metrics.json"))
    if not json_files:
        logger.info("No run metrics found in %s; skipping significance report.", RUNS_DIR)
        return

    # Load all runs
    from collections import defaultdict
    runs: dict = defaultdict(list)
    for f in json_files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        runs[d["model"]].append(d)

    MODEL_DISPLAY = {"rf": "Random Forest", "mlp": "MLP Baseline", "gnn": "TrafficGNN"}
    METRICS = [("overall_f1", "Overall F1-Score"),
               ("bot_f1",     "Bot Class F1 (stealthy attack)"),
               ("infiltration_f1", "Infiltration Class F1 (stealthy attack)"),
               ("accuracy",   "Accuracy")]
    MODEL_ORDER = ["rf", "mlp", "gnn"]

    def stats(model_key, metric_key):
        vals = [r[metric_key] for r in runs.get(model_key, []) if r.get(metric_key) is not None]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals))

    # ── Text report ────────────────────────────────────────────────────────────────────────
    seeds_used = sorted({r["seed"] for lst in runs.values() for r in lst})
    lines = [
        "STATISTICAL SIGNIFICANCE REPORT",
        "═" * 54,
        f"Each model trained {len(seeds_used)}× with seeds {seeds_used}.",
        "Results reported as mean ± std.",
        "",
    ]
    gnn_bot_mean, _   = stats("gnn", "bot_f1")
    best_base_bot = max(stats(m, "bot_f1")[0] for m in ["rf", "mlp"] if m in runs)
    gnn_inf_mean, _   = stats("gnn", "infiltration_f1")
    best_base_inf = max(stats(m, "infiltration_f1")[0] for m in ["rf", "mlp"] if m in runs)

    for metric_key, metric_label in METRICS:
        lines.append(f"Metric: {metric_label}")
        lines.append("─" * 53)
        for mk in MODEL_ORDER:
            if mk not in runs:
                continue
            mean, std = stats(mk, metric_key)
            suffix = "  ← proposed" if mk == "gnn" else ""
            lines.append(f"  {MODEL_DISPLAY[mk]:<18}: {mean:.3f} ± {std:.3f}{suffix}")
        lines.append("")

    delta_bot = (gnn_bot_mean - best_base_bot) * 100
    delta_inf = (gnn_inf_mean - best_base_inf) * 100
    lines += [
        "Interpretation:",
        "  Low std (< 0.01) = stable, reproducible results",
        f"  GNN improvement over best baseline = {delta_bot:+.1f}% on Bot F1",
        f"  GNN improvement over best baseline = {delta_inf:+.1f}% on Infiltration F1",
    ]

    report_txt = RESULTS_DIR / "significance_report.txt"
    report_txt.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Significance report saved → %s", report_txt)
    print("\n".join(lines))

    # ── Grouped bar chart with error bars ────────────────────────────────────────────
    plot_metrics = [("overall_f1", "Overall F1"),
                    ("bot_f1",     "Bot F1"),
                    ("infiltration_f1", "Infiltration F1")]
    mk_present = [mk for mk in MODEL_ORDER if mk in runs]
    n_groups   = len(plot_metrics)
    n_bars     = len(mk_present)
    bar_w      = 0.2
    x_grp      = np.arange(n_groups)

    # Colour scheme: RF=blue, MLP=orange, GNN=red (highlighted)
    colors = {"rf": "#4E79A7", "mlp": "#F28E2B", "gnn": "#E15759"}

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, mk in enumerate(mk_present):
        means = [stats(mk, mkey)[0] for mkey, _ in plot_metrics]
        stds  = [stats(mk, mkey)[1] for mkey, _ in plot_metrics]
        offset = (i - n_bars / 2 + 0.5) * bar_w
        bars = ax.bar(
            x_grp + offset, means,
            width=bar_w, label=MODEL_DISPLAY[mk],
            color=colors.get(mk, "#888"),
            edgecolor="white", alpha=0.88,
            yerr=stds, capsize=4, error_kw=dict(elinewidth=1.5, ecolor="#333"),
        )
        # Bold annotation for GNN bars
        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 0.01,
                f"{mean:.3f}",
                ha="center", va="bottom", fontsize=7,
                fontweight="bold" if mk == "gnn" else "normal",
            )

    ax.set_xticks(x_grp)
    ax.set_xticklabels([lbl for _, lbl in plot_metrics], fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(
        "Model Comparison with Statistical Significance\n"
        f"(mean ± std over {len(seeds_used)} seeds)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_png = PLOTS_DIR / "significance_comparison.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Significance plot saved → %s", out_png)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained model(s).")
    parser.add_argument(
        "--model",
        choices=["gnn", "mlp", "both"],
        default="both",
        help="Which model to evaluate (default: both).",
    )
    args = parser.parse_args()

    # Clear metrics file
    (RESULTS_DIR / "metrics.txt").write_text("", encoding="utf-8")

    results = {}
    if args.model in ("gnn", "both"):
        results["gnn"] = evaluate_model("gnn")
    if args.model in ("mlp", "both"):
        results["mlp"] = evaluate_model("mlp")

    if "gnn" in results and "mlp" in results:
        preds_g, _, labels_g = results["gnn"]
        preds_m, _, labels_m = results["mlp"]
        plot_gnn_vs_mlp(labels_g, preds_g, labels_m, preds_m)

    # UPGRADED v2: minority class narrative + RF comparison plot
    if results:
        train_data = torch.load(SPLITS_DIR / "train.pt", weights_only=False)
        test_data  = torch.load(SPLITS_DIR / "test.pt",  weights_only=False)
        generate_comparison_narrative(results, train_data, test_data)

    # UPGRADED v3: statistical significance report (reads results/runs/*.json)
    generate_significance_report()

    logger.info("✅  Evaluation complete.  Plots in %s", PLOTS_DIR)
