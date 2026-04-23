"""
evaluate.py
Evaluation, diagnostics, and multi-seed significance reporting.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import subgraph

from config import (
    ALL_MODEL_TYPES,
    CLASS_NAMES,
    METRICS_PATH,
    NUM_CLASSES,
    ENCODER_PATH,
    PLOTS_DIR,
    RUNS_DIR,
    SIGNIFICANCE_PATH,
    SKLEARN_MODEL_TYPES,
    TORCH_MODEL_TYPES,
    get_model_path,
    get_split_paths,
)
from model import get_model

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# CLASS_NAMES imported from config — single source of truth (5 classes)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _ci95(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    half_width = 1.96 * std / np.sqrt(arr.size)
    return mean - half_width, mean + half_width


def _safe_ttest(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    try:
        from scipy.stats import ttest_ind

        _, p_value = ttest_ind(np.asarray(a), np.asarray(b), equal_var=False)
        return float(p_value)
    except Exception:
        return None


def _load_model(model_type: str, num_features: int, seed: int):
    model_path = get_model_path(model_type=model_type, seed=seed)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    if model_type in TORCH_MODEL_TYPES:
        # Derive num_classes from encoder if present, otherwise fall back to config
        num_classes_local = NUM_CLASSES
        try:
            if Path(ENCODER_PATH).exists():
                enc = joblib.load(ENCODER_PATH)
                names = enc.get("class_names") if isinstance(enc, dict) else None
                if names:
                    num_classes_local = len(names)
        except Exception:
            pass

        model = get_model(model_type=model_type, num_features=num_features, num_classes=num_classes_local)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        return model

    if model_type in SKLEARN_MODEL_TYPES:
        return joblib.load(model_path)

    raise ValueError(f"Unsupported model_type '{model_type}'")


def _predict(model_type: str, model, data: Data) -> tuple[np.ndarray, np.ndarray | None]:
    y_true = data.y.cpu().numpy()

    if model_type in TORCH_MODEL_TYPES:
        loader = DataLoader([data], batch_size=len(data.x), shuffle=False)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(DEVICE)
                logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
                probs = torch.exp(logits).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                return preds, probs

    x = data.x.cpu().numpy()
    preds = model.predict(x)
    probs = model.predict_proba(x) if hasattr(model, "predict_proba") else None
    return preds, probs


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # Prefer authoritative class names from the preprocessing encoder if available
    class_names = None
    try:
        if Path(ENCODER_PATH).exists():
            enc = joblib.load(ENCODER_PATH)
            class_names = enc.get("class_names", None) if isinstance(enc, dict) else None
    except Exception:
        class_names = None

    if class_names is None:
        class_names = CLASS_NAMES

    def _name_for(idx):
        try:
            if isinstance(class_names, dict):
                return class_names.get(int(idx), f"cls_{idx}")
            return class_names[int(idx)]
        except Exception:
            return f"cls_{idx}"

    active_labels = sorted(set(y_true) | set(y_pred))
    active_names = [_name_for(i) for i in active_labels]
    report = classification_report(
        y_true, y_pred, labels=active_labels,
        target_names=active_names, output_dict=True, zero_division=0,
    )

    # Determine bot/web indices robustly from class names
    bot_idx = None
    web_idx = None
    if isinstance(class_names, dict):
        for k, v in class_names.items():
            name = str(v).lower()
            if "bot" in name and bot_idx is None:
                bot_idx = int(k)
            if "web" in name and web_idx is None:
                web_idx = int(k)
    else:
        for k, v in enumerate(class_names):
            name = str(v).lower()
            if "bot" in name and bot_idx is None:
                bot_idx = int(k)
            if "web" in name and web_idx is None:
                web_idx = int(k)

    bot_idx = 3 if bot_idx is None else bot_idx
    web_idx = 4 if web_idx is None else web_idx

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "overall_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "bot_f1": float(f1_score(y_true == bot_idx, y_pred == bot_idx, average="binary", zero_division=0)),
        "webattack_f1": float(f1_score(y_true == web_idx, y_pred == web_idx, average="binary", zero_division=0)),
        "report": report,
    }


def save_metrics_block(model_type: str, split_mode: str, window_size: int, metrics: dict) -> None:
    lines = [
        "=" * 72,
        f"Model: {model_type.upper()} | split_mode={split_mode} | window={window_size}",
        "=" * 72,
        f"Accuracy            : {metrics['accuracy']:.4f}",
        f"Macro F1            : {metrics['overall_f1']:.4f}",
        f"Bot F1              : {metrics['bot_f1']:.4f}",
        f"WebAttack F1        : {metrics['webattack_f1']:.4f}",
        "",
    ]
    with open(METRICS_PATH, "a", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(lines) + "\n")


def plot_tsne_embeddings(
    model,
    data: Data,
    device: torch.device,
    n_samples: int = 500,
    save_path: Path | None = None,
) -> None:
    """Extract node embeddings and visualize with t-SNE on a valid relabeled subgraph."""
    if not hasattr(model, "get_embeddings"):
        logger.warning("Model lacks get_embeddings(); skipping t-SNE")
        return

    model.eval()
    n = min(n_samples, data.num_nodes)
    subset_idx = torch.randperm(data.num_nodes)[:n]

    sub_edge_index, _, edge_mask = subgraph(
        subset_idx,
        data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes,
        return_edge_mask=True,
    )

    sub_data = Data(
        x=data.x[subset_idx],
        edge_index=sub_edge_index,
        y=data.y[subset_idx],
    )
    if getattr(data, "edge_weight", None) is not None:
        sub_data.edge_weight = data.edge_weight[edge_mask]

    with torch.no_grad():
        sub_data = sub_data.to(device)
        embeddings = model.get_embeddings(sub_data).cpu().numpy()

    coords = TSNE(n_components=2, random_state=SEED, perplexity=30, max_iter=1000).fit_transform(embeddings)

    labels_np = sub_data.y.cpu().numpy()
    # Use a dynamic colormap to handle any number of classes
    cmap = plt.cm.get_cmap("tab10", len(CLASS_NAMES))

    fig, ax = plt.subplots(figsize=(10, 8))
    for idx, name in enumerate(CLASS_NAMES):
        mask = labels_np == idx
        if np.any(mask):
            ax.scatter(coords[mask, 0], coords[mask, 1], color=cmap(idx), label=name, alpha=0.65, s=20)

    ax.set_title(f"t-SNE of node embeddings (n={n})")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    out = save_path or (PLOTS_DIR / "tsne_embeddings.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_one_model(
    model_type: str,
    seed: int,
    split_mode: str,
    window_size: int,
    tsne_samples: int,
) -> dict:
    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    test_data = torch.load(split_paths["test"])
    model = _load_model(model_type=model_type, num_features=int(test_data.x.shape[1]), seed=seed)

    y_true = test_data.y.cpu().numpy()
    y_pred, _ = _predict(model_type=model_type, model=model, data=test_data)

    metrics = _compute_metrics(y_true, y_pred)
    save_metrics_block(model_type=model_type, split_mode=split_mode, window_size=window_size, metrics=metrics)

    if model_type == "gnn":
        plot_tsne_embeddings(model=model, data=test_data, device=DEVICE, n_samples=tsne_samples)

    logger.info(
        "Eval complete model=%s seed=%d split=%s window=%d f1=%.4f",
        model_type,
        seed,
        split_mode,
        window_size,
        metrics["overall_f1"],
    )
    return metrics


def generate_significance_report(split_mode: str, window_size: int) -> dict[str, dict[str, dict[str, float]]]:
    run_files = sorted(glob.glob(str(RUNS_DIR / f"*_seed*_{split_mode}_w{window_size}.json")))
    if not run_files:
        logger.warning("No run files found for split=%s window=%d", split_mode, window_size)
        return {}

    grouped: dict[str, list[dict]] = {}
    for path in run_files:
        with open(path, encoding="utf-8") as file_obj:
            row = json.load(file_obj)
        grouped.setdefault(row["model"], []).append(row)

    metric_keys = ["overall_f1", "bot_f1", "webattack_f1", "accuracy"]
    summary: dict[str, dict[str, dict[str, float]]] = {}

    lines = [
        "STATISTICAL SIGNIFICANCE REPORT",
        "=" * 72,
        f"Split mode: {split_mode}",
        f"Window size: {window_size}",
        f"Runs loaded: {len(run_files)}",
        "",
    ]

    for model_name in sorted(grouped.keys()):
        summary[model_name] = {}
        lines.append(f"Model: {model_name}")
        lines.append("-" * 72)

        for metric in metric_keys:
            values = [float(item[metric]) for item in grouped[model_name] if item.get(metric) is not None]
            if not values:
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            ci_low, ci_high = _ci95(values)

            summary[model_name][metric] = {
                "mean": mean,
                "std": std,
                "n": float(len(values)),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
            lines.append(
                f"{metric:<20} mean={mean:.4f} std={std:.4f} n={len(values)} "
                f"95%CI=[{ci_low:.4f}, {ci_high:.4f}]"
            )
        lines.append("")

    if "gnn" in grouped:
        lines.append("GNN vs Baseline significance (Welch t-test, when available):")
        lines.append("-" * 72)
        gnn_values = {metric: [float(item[metric]) for item in grouped["gnn"] if item.get(metric) is not None] for metric in metric_keys}
        for baseline in [m for m in grouped.keys() if m != "gnn"]:
            lines.append(f"Baseline: {baseline}")
            for metric in metric_keys:
                p_value = _safe_ttest(gnn_values[metric], [float(item[metric]) for item in grouped[baseline] if item.get(metric) is not None])
                if p_value is None:
                    lines.append(f"  {metric:<18} p-value: unavailable (need >=2 seeds per model and scipy)")
                else:
                    lines.append(f"  {metric:<18} p-value: {p_value:.6f}")
            lines.append("")

    report_text = "\n".join(lines)
    with open(SIGNIFICANCE_PATH, "w", encoding="utf-8") as file_obj:
        file_obj.write(report_text)

    # also persist machine-readable summary for README ingestion
    flat_rows: list[dict] = []
    for model_name, model_metrics in summary.items():
        for metric_name, stats in model_metrics.items():
            flat_rows.append({"model": model_name, "metric": metric_name, **stats})
    if flat_rows:
        pd.DataFrame(flat_rows).to_csv(Path(SIGNIFICANCE_PATH).with_suffix(".csv"), index=False)

    logger.info("Saved significance report -> %s", SIGNIFICANCE_PATH)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model checkpoints and summarize significance")
    parser.add_argument(
        "--model_type",
        type=str,
        default="all",
        choices=["all", *ALL_MODEL_TYPES],
        help="Model to evaluate",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Checkpoint seed")
    parser.add_argument(
        "--split_mode",
        type=str,
        default="random",
        choices=["random", "time", "host"],
        help="Evaluation split strategy",
    )
    parser.add_argument("--window_size", type=int, default=30, help="Graph edge window in seconds")
    parser.add_argument("--tsne_samples", type=int, default=500, help="t-SNE sample size for GNN")
    parser.add_argument("--significance_only", action="store_true", help="Skip per-model evaluation")
    args = parser.parse_args()

    if not args.significance_only:
        METRICS_PATH.write_text("", encoding="utf-8")
        selected_models = list(ALL_MODEL_TYPES) if args.model_type == "all" else [args.model_type]
        for model_type in selected_models:
            try:
                evaluate_one_model(
                    model_type=model_type,
                    seed=args.seed,
                    split_mode=args.split_mode,
                    window_size=args.window_size,
                    tsne_samples=args.tsne_samples,
                )
            except FileNotFoundError:
                logger.warning("Skipping %s because checkpoint is missing", model_type)

    generate_significance_report(split_mode=args.split_mode, window_size=args.window_size)


if __name__ == "__main__":
    main()
