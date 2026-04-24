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
from torch_geometric.loader import DataLoader, NeighborLoader
from torch_geometric.utils import subgraph

from config import (
    ALL_MODEL_TYPES,
    METRICS_PATH,
    PLOTS_DIR,
    RUNS_DIR,
    SIGNIFICANCE_PATH,
    SKLEARN_MODEL_TYPES,
    TORCH_MODEL_TYPES,
    get_dataset_config,
    get_model_path,
    get_split_paths,
)
from model import get_model
from train import build_inductive_context_graph

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def _normalize_class_names(class_names: list[str] | dict[int, str]) -> list[str]:
    if isinstance(class_names, dict):
        return [str(class_names[k]) for k in sorted(class_names.keys())]
    return [str(name) for name in class_names]


def _class_index_by_token(class_names: list[str], token: str, default: int) -> int:
    token = token.lower()
    for idx, name in enumerate(class_names):
        if token in str(name).lower():
            return idx
    return default


def _load_model(model_type: str, num_features: int, num_classes: int, seed: int):
    model_path = get_model_path(model_type=model_type, seed=seed)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    if model_type in TORCH_MODEL_TYPES:
        model = get_model(model_type=model_type, num_features=num_features, num_classes=num_classes)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()
        return model

    if model_type in SKLEARN_MODEL_TYPES:
        return joblib.load(model_path)

    raise ValueError(f"Unsupported model_type '{model_type}'")


def _predict_fullgraph_torch(model, data: Data) -> np.ndarray:
    loader = DataLoader([data], batch_size=len(data.x), shuffle=False)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
            return logits.argmax(dim=1).cpu().numpy()
    return np.asarray([], dtype=np.int64)


def _predict_inductive_torch(model, context_graph: Data, input_mask: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    loader = NeighborLoader(
        context_graph,
        num_neighbors=[10, 5],
        input_nodes=input_mask,
        batch_size=512,
        shuffle=False,
    )
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            n_seed = int(batch.batch_size)
            logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
            preds.append(logits[:n_seed].argmax(dim=1).cpu().numpy())
            trues.append(batch.y[:n_seed].cpu().numpy())

    if not preds:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    return np.concatenate(trues), np.concatenate(preds)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    active_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    active_names = [class_names[i] if i < len(class_names) else f"cls_{i}" for i in active_labels]
    report = classification_report(
        y_true,
        y_pred,
        labels=active_labels,
        target_names=active_names,
        output_dict=True,
        zero_division=0,
    )

    bot_idx = _class_index_by_token(class_names, "bot", default=3)
    web_idx = _class_index_by_token(class_names, "web", default=4)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "overall_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "bot_f1": float(f1_score(y_true == bot_idx, y_pred == bot_idx, average="binary", zero_division=0)),
        "webattack_f1": float(
            f1_score(y_true == web_idx, y_pred == web_idx, average="binary", zero_division=0)
        ),
        "report": report,
    }


def save_metrics_block(
    model_type: str,
    dataset: str,
    eval_mode: str,
    split_mode: str,
    window_size: int,
    metrics: dict,
) -> None:
    lines = [
        "=" * 72,
        (
            f"Model: {model_type.upper()} | dataset={dataset} | eval_mode={eval_mode} "
            f"| split_mode={split_mode} | window={window_size}"
        ),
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
    class_names: list[str],
    device: torch.device,
    n_samples: int = 500,
    save_path: Path | None = None,
) -> None:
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

    sub_data = Data(x=data.x[subset_idx], edge_index=sub_edge_index, y=data.y[subset_idx])
    if getattr(data, "edge_weight", None) is not None:
        sub_data.edge_weight = data.edge_weight[edge_mask]

    with torch.no_grad():
        sub_data = sub_data.to(device)
        embeddings = model.get_embeddings(sub_data).cpu().numpy()

    coords = TSNE(n_components=2, random_state=SEED, perplexity=30, max_iter=1000).fit_transform(embeddings)
    labels_np = sub_data.y.cpu().numpy()
    cmap = plt.cm.get_cmap("tab10", max(2, len(class_names)))

    fig, ax = plt.subplots(figsize=(10, 8))
    for idx, name in enumerate(class_names):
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
    dataset: str = "unsw_nb15",
    eval_mode: str = "inductive",
    split_mode: str = "time",
    window_size: int = 30,
    tsne_samples: int = 500,
) -> dict:
    cfg = get_dataset_config(dataset)
    class_names = _normalize_class_names(cfg["class_names"])
    num_classes = int(cfg["num_classes"])

    if eval_mode == "inductive":
        graph_path = cfg["unified_graph_path"]
        if graph_path is None or not Path(graph_path).exists():
            raise FileNotFoundError(
                f"Unified graph not found: {graph_path}. "
                f"Run graph_builder first for dataset={dataset}."
            )
        full_graph = torch.load(graph_path, weights_only=False)
        model = _load_model(
            model_type=model_type,
            num_features=int(full_graph.x.shape[1]),
            num_classes=num_classes,
            seed=seed,
        )

        if model_type in TORCH_MODEL_TYPES:
            test_context = build_inductive_context_graph(full_graph, target_mask=full_graph.test_mask)
            y_true, y_pred = _predict_inductive_torch(model, test_context, test_context.test_mask)
            tsne_data = test_context
        else:
            x_test = full_graph.x[full_graph.test_mask].cpu().numpy()
            y_true = full_graph.y[full_graph.test_mask].cpu().numpy()
            y_pred = model.predict(x_test)
            tsne_data = None

    else:
        split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
        test_data = torch.load(split_paths["test"], weights_only=False)
        model = _load_model(
            model_type=model_type,
            num_features=int(test_data.x.shape[1]),
            num_classes=num_classes,
            seed=seed,
        )

        y_true = test_data.y.cpu().numpy()
        if model_type in TORCH_MODEL_TYPES:
            y_pred = _predict_fullgraph_torch(model, test_data)
            tsne_data = test_data
        else:
            y_pred = model.predict(test_data.x.cpu().numpy())
            tsne_data = None

    metrics = _compute_metrics(y_true, y_pred, class_names=class_names)
    save_metrics_block(
        model_type=model_type,
        dataset=dataset,
        eval_mode=eval_mode,
        split_mode=split_mode,
        window_size=window_size,
        metrics=metrics,
    )

    if model_type in {"gnn", "egraphsage"} and tsne_data is not None:
        plot_tsne_embeddings(
            model=model,
            data=tsne_data,
            class_names=class_names,
            device=DEVICE,
            n_samples=tsne_samples,
        )

    logger.info(
        "Eval complete model=%s seed=%d dataset=%s eval_mode=%s split=%s window=%d f1=%.4f",
        model_type,
        seed,
        dataset,
        eval_mode,
        split_mode,
        window_size,
        metrics["overall_f1"],
    )
    return metrics


def generate_significance_report(
    split_mode: str,
    window_size: int,
    dataset: str | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    run_files = sorted(glob.glob(str(RUNS_DIR / f"*_seed*_{split_mode}_w{window_size}.json")))
    if not run_files:
        logger.warning("No run files found for split=%s window=%d", split_mode, window_size)
        return {}

    grouped: dict[str, list[dict]] = {}
    for path in run_files:
        with open(path, encoding="utf-8") as file_obj:
            row = json.load(file_obj)

        if dataset is not None:
            row_dataset = row.get("dataset")
            if row_dataset is not None and row_dataset != dataset:
                continue

        grouped.setdefault(row["model"], []).append(row)

    if not grouped:
        logger.warning("No run files matched dataset=%s split=%s window=%d", dataset, split_mode, window_size)
        return {}

    metric_keys = ["overall_f1", "bot_f1", "webattack_f1", "accuracy"]
    summary: dict[str, dict[str, dict[str, float]]] = {}

    lines = [
        "STATISTICAL SIGNIFICANCE REPORT",
        "=" * 72,
        f"Dataset filter: {dataset if dataset is not None else 'all'}",
        f"Split mode: {split_mode}",
        f"Window size: {window_size}",
        f"Runs loaded: {sum(len(v) for v in grouped.values())}",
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
        gnn_values = {
            metric: [float(item[metric]) for item in grouped["gnn"] if item.get(metric) is not None]
            for metric in metric_keys
        }
        for baseline in [m for m in grouped.keys() if m != "gnn"]:
            lines.append(f"Baseline: {baseline}")
            for metric in metric_keys:
                baseline_values = [
                    float(item[metric]) for item in grouped[baseline] if item.get(metric) is not None
                ]
                p_value = _safe_ttest(gnn_values[metric], baseline_values)
                if p_value is None:
                    lines.append(
                        f"  {metric:<18} p-value: unavailable "
                        "(need >=2 seeds per model and scipy)"
                    )
                else:
                    lines.append(f"  {metric:<18} p-value: {p_value:.6f}")
            lines.append("")

    report_text = "\n".join(lines)
    with open(SIGNIFICANCE_PATH, "w", encoding="utf-8") as file_obj:
        file_obj.write(report_text)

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
    parser.add_argument("--dataset", type=str, default="unsw_nb15", choices=["unsw_nb15", "cicids2017"])
    parser.add_argument("--eval_mode", type=str, default="inductive", choices=["inductive", "transductive"])
    parser.add_argument(
        "--split_mode",
        type=str,
        default="time",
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
                    dataset=args.dataset,
                    eval_mode=args.eval_mode,
                    split_mode=args.split_mode,
                    window_size=args.window_size,
                    tsne_samples=args.tsne_samples,
                )
            except FileNotFoundError:
                logger.warning("Skipping %s because checkpoint is missing", model_type)

    generate_significance_report(
        split_mode=args.split_mode,
        window_size=args.window_size,
        dataset=args.dataset,
    )


if __name__ == "__main__":
    main()