"""
visualize.py — Results visualization for the Encrypted Traffic GNN project.

Generates publication-quality figures from run metrics:
- Confusion matrix heatmaps
- Per-class F1 bar charts
- Training loss/F1 curves
- Model comparison radar chart
- Class distribution charts

Usage:
    python src/visualize.py --split_mode time --window_size 30
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, classification_report

from config import (
    CLASS_NAMES,
    NUM_CLASSES,
    PLOTS_DIR,
    RUNS_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# Use a clean style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

MODELS = ["gnn", "mlp", "cnn1d", "tabtransformer", "rf", "xgboost", "lightgbm"]
SEEDS = [42, 43, 44, 45, 46]
COLORS = {
    "gnn": "#e74c3c",
    "mlp": "#3498db",
    "cnn1d": "#2ecc71",
    "tabtransformer": "#9b59b6",
    "rf": "#f39c12",
    "xgboost": "#1abc9c",
    "lightgbm": "#e67e22",
}


def _load_run(model: str, seed: int, split_mode: str, window_size: int) -> dict | None:
    path = RUNS_DIR / f"{model}_seed{seed}_{split_mode}_w{window_size}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def plot_confusion_matrix(model: str, seed: int, split_mode: str, window_size: int) -> None:
    """Plot confusion matrix heatmap for a single model/seed."""
    run = _load_run(model, seed, split_mode, window_size)
    if run is None or "y_true" not in run:
        logger.warning("No y_true/y_pred for %s seed=%d — skipping confusion matrix", model, seed)
        return

    y_true = np.array(run["y_true"])
    y_pred = np.array(run["y_pred"])
    active_labels = sorted(set(y_true) | set(y_pred))
    active_names = [CLASS_NAMES[i] for i in active_labels if i < len(CLASS_NAMES)]

    cm = confusion_matrix(y_true, y_pred, labels=active_labels[:len(active_names)])

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=active_names, yticklabels=active_names,
        ax=ax, cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model.upper()} (seed={seed})")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / f"confusion_{model}_seed{seed}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix: %s", model)


def plot_per_class_f1_comparison(split_mode: str, window_size: int) -> None:
    """Bar chart comparing per-class F1 across all models (using seed 42)."""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(NUM_CLASSES)
    width = 0.11
    offsets = np.linspace(-width * 3, width * 3, len(MODELS))

    for i, model in enumerate(MODELS):
        run = _load_run(model, 42, split_mode, window_size)
        if run is None or "y_true" not in run:
            continue
        y_true = np.array(run["y_true"])
        y_pred = np.array(run["y_pred"])

        f1s = []
        for cls in range(NUM_CLASSES):
            f1 = f1_score(y_true == cls, y_pred == cls, average="binary", zero_division=0)
            f1s.append(f1)

        ax.bar(x + offsets[i], f1s, width * 0.9, label=model.upper(), color=COLORS.get(model, "#999"))

    ax.set_xlabel("Class")
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score by Model (seed=42)")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES[:NUM_CLASSES], rotation=15)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "per_class_f1_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved per-class F1 comparison chart")


def plot_model_comparison_summary(split_mode: str, window_size: int) -> None:
    """Grouped bar chart: macro F1 mean ± std across 5 seeds for all models."""
    fig, ax = plt.subplots(figsize=(10, 6))

    model_names = []
    means = []
    stds = []
    colors = []

    for model in MODELS:
        f1s = []
        for seed in SEEDS:
            run = _load_run(model, seed, split_mode, window_size)
            if run is None:
                continue
            f1s.append(run.get("overall_f1", 0.0))

        if f1s:
            model_names.append(model.upper())
            means.append(np.mean(f1s))
            stds.append(np.std(f1s))
            colors.append(COLORS.get(model, "#999"))

    y_pos = np.arange(len(model_names))
    bars = ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.85,
                   edgecolor="black", linewidth=0.5, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(model_names)
    ax.set_xlabel("Macro F1 (mean ± std, 5 seeds)")
    ax.set_title(f"Model Comparison — {split_mode} split, w={window_size}s")
    ax.set_xlim(0, max(means) * 1.3 if means else 1.0)
    ax.grid(axis="x", alpha=0.3)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{mean:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "model_comparison_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison summary chart")


def plot_class_distribution(split_mode: str, window_size: int) -> None:
    """Bar chart showing test set class distribution."""
    import torch
    from config import get_split_paths

    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    test_path = split_paths["test"]
    if not test_path.exists():
        logger.warning("Test split not found: %s", test_path)
        return

    test_data = torch.load(test_path, weights_only=False)
    labels = test_data.y.numpy()
    unique, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]
    names = [CLASS_NAMES[u] if u < len(CLASS_NAMES) else f"Class {u}" for u in unique]

    bars = ax.bar(names, counts, color=[bar_colors[u % len(bar_colors)] for u in unique],
                  edgecolor="black", linewidth=0.5)
    for bar, count in zip(bars, counts):
        pct = count / len(labels) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Attack Class")
    ax.set_ylabel("Sample Count")
    ax.set_title(f"Test Set Class Distribution ({split_mode} split)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "test_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved test class distribution chart")


def generate_all_plots(split_mode: str = "time", window_size: int = 30) -> None:
    """Generate all visualization plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrices for key models
    for model in ["gnn", "cnn1d", "mlp", "lightgbm"]:
        plot_confusion_matrix(model, 42, split_mode, window_size)

    # 2. Per-class F1 comparison
    plot_per_class_f1_comparison(split_mode, window_size)

    # 3. Model comparison summary
    plot_model_comparison_summary(split_mode, window_size)

    # 4. Class distribution
    plot_class_distribution(split_mode, window_size)

    logger.info("All visualization plots generated in %s", PLOTS_DIR)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate result visualizations")
    parser.add_argument("--split_mode", type=str, default="time")
    parser.add_argument("--window_size", type=int, default=30)
    args = parser.parse_args()
    generate_all_plots(split_mode=args.split_mode, window_size=args.window_size)
