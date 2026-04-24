"""
train.py
Training pipeline for graph and tabular baselines.

Two training modes:
  transductive (legacy CIC-IDS2017 split files)
  inductive   (UNSW unified graph + NeighborLoader)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader, NeighborLoader

from config import (
    ALL_MODEL_TYPES,
    ARTIFACT_VERSION,
    SKLEARN_MODEL_TYPES,
    TORCH_MODEL_TYPES,
    get_dataset_config,
    get_model_manifest_path,
    get_model_path,
    get_run_metrics_path,
    get_split_paths,
)
from model import get_model

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_EPOCHS_DEFAULT = 60
BATCH_SIZE = 1024
NEIGHBOR_BATCH_SIZE = 512
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
LR_PATIENCE = 4
LR_FACTOR = 0.5
DEFAULT_NEIGHBORS = [10, 5]

MODEL_HYPERPARAMS: dict[str, dict] = {
    "gnn": {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3},
    "egraphsage": {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3},
    "mlp": {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3},
    "cnn1d": {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2},
    "tabtransformer": {"lr": 3e-4, "weight_decay": 5e-5, "dropout": 0.2},
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """Focal loss for imbalanced multi-class classification."""

    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.nll_loss(inputs, targets, weight=self.alpha, reduction="none")  # type: ignore[arg-type]
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def _binary_class_f1(y_true: np.ndarray, y_pred: np.ndarray, class_idx: int) -> float:
    if class_idx < 0:
        return 0.0
    if class_idx not in np.unique(y_true):
        return 0.0
    return float(
        f1_score(y_true == class_idx, y_pred == class_idx, average="binary", zero_division=0)
    )


def summarize_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, float]:
    bot_idx = _class_index_by_token(class_names, "bot", default=3)
    web_idx = _class_index_by_token(class_names, "web", default=4)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "overall_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "bot_f1": _binary_class_f1(y_true, y_pred, class_idx=bot_idx),
        "webattack_f1": _binary_class_f1(y_true, y_pred, class_idx=web_idx),
    }


def load_splits(window_size: int, split_mode: str) -> tuple[Data, Data, Data]:
    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    train_data = torch.load(split_paths["train"], weights_only=False)
    val_data = torch.load(split_paths["val"], weights_only=False)
    test_data = torch.load(split_paths["test"], weights_only=False)
    return train_data, val_data, test_data


def load_unified_graph(dataset: str = "unsw_nb15") -> Data:
    cfg = get_dataset_config(dataset)
    graph_path = cfg["unified_graph_path"]
    if graph_path is None or not Path(graph_path).exists():
        raise FileNotFoundError(
            f"Unified graph not found: {graph_path}\n"
            f"Run: python src/graph_builder.py --dataset {dataset} --split_mode time"
        )
    return torch.load(graph_path, weights_only=False)


def build_inductive_context_graph(graph: Data, target_mask: torch.Tensor | None = None) -> Data:
    """Build leakage-safe context graph for inductive training/evaluation.

    Rules:
    - Keep train<->train edges always.
    - If target_mask is provided, keep train<->target edges.
    - Drop target<->target edges except explicit self-loops.
    - Drop all edges touching val/test nodes not in target_mask.
    """
    if not hasattr(graph, "train_mask"):
        raise ValueError("Unified graph must include train_mask")

    train_mask = graph.train_mask.bool()
    src = graph.edge_index[0]
    dst = graph.edge_index[1]

    src_train = train_mask[src]
    dst_train = train_mask[dst]
    keep = src_train & dst_train

    if target_mask is not None:
        target_mask = target_mask.bool()
        src_target = target_mask[src]
        dst_target = target_mask[dst]
        keep |= (src_train & dst_target) | (src_target & dst_train)
        keep |= src_target & dst_target & (src == dst)

    filtered_edge_index = graph.edge_index[:, keep]
    context = Data(x=graph.x, y=graph.y, edge_index=filtered_edge_index)

    if getattr(graph, "edge_weight", None) is not None:
        context.edge_weight = graph.edge_weight[keep]

    for mask_name in ["train_mask", "val_mask", "test_mask"]:
        if hasattr(graph, mask_name):
            setattr(context, mask_name, getattr(graph, mask_name))

    return context


def _make_focal_criterion(y_train: torch.Tensor, num_classes: int) -> FocalLoss:
    counts = torch.bincount(y_train, minlength=num_classes).float().clamp(min=1.0)
    alpha = 1.0 / counts
    alpha = alpha / alpha.sum()
    return FocalLoss(alpha=alpha.to(DEVICE), gamma=2.0)


def _evaluate_torch_fullgraph(
    model: nn.Module,
    data: Data,
    criterion: nn.Module | None = None,
) -> tuple[float, np.ndarray]:
    loader = DataLoader([data], batch_size=BATCH_SIZE, shuffle=False)
    model.eval()
    losses: list[float] = []
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
            if criterion is not None:
                losses.append(float(criterion(logits, batch.y).item()))
            preds.append(logits.argmax(dim=1).cpu().numpy())

    loss_value = float(np.mean(losses)) if losses else 0.0
    pred = np.concatenate(preds, axis=0)
    return loss_value, pred


def _evaluate_inductive(
    model: nn.Module,
    context_graph: Data,
    input_mask: torch.Tensor,
    criterion: nn.Module | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    loader = NeighborLoader(
        context_graph,
        num_neighbors=DEFAULT_NEIGHBORS,
        input_nodes=input_mask,
        batch_size=NEIGHBOR_BATCH_SIZE,
        shuffle=False,
    )
    model.eval()
    all_preds: list[np.ndarray] = []
    all_trues: list[np.ndarray] = []
    losses: list[float] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            n_seed = int(batch.batch_size)
            logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
            logits_seed = logits[:n_seed]
            y_seed = batch.y[:n_seed]

            if criterion is not None:
                losses.append(float(criterion(logits_seed, y_seed).item()))

            all_preds.append(logits_seed.argmax(dim=1).cpu().numpy())
            all_trues.append(y_seed.cpu().numpy())

    if not all_preds:
        return 0.0, np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)

    return (
        float(np.mean(losses)) if losses else 0.0,
        np.concatenate(all_preds),
        np.concatenate(all_trues),
    )


def _train_torch_inductive(
    model_type: str,
    graph: Data,
    num_classes: int,
    seed: int,
    max_epochs: int,
) -> tuple[nn.Module, float, dict[str, list[float]], Path]:
    set_seed(seed)
    hp = MODEL_HYPERPARAMS.get(model_type, {"lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": 0.3})

    model = get_model(
        model_type=model_type,
        num_features=int(graph.x.shape[1]),
        num_classes=num_classes,
        dropout=hp["dropout"],
    ).to(DEVICE)

    train_context = build_inductive_context_graph(graph, target_mask=None)
    val_context = build_inductive_context_graph(graph, target_mask=graph.val_mask)

    y_train = graph.y[graph.train_mask]
    criterion = _make_focal_criterion(y_train, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=LR_PATIENCE, factor=LR_FACTOR)

    train_loader = NeighborLoader(
        train_context,
        num_neighbors=DEFAULT_NEIGHBORS,
        input_nodes=train_context.train_mask,
        batch_size=NEIGHBOR_BATCH_SIZE,
        shuffle=True,
    )

    best_val_loss = float("inf")
    patience_count = 0
    best_path = get_model_path(model_type=model_type, seed=seed)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []

        for batch in train_loader:
            batch = batch.to(DEVICE)
            n_seed = int(batch.batch_size)

            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
            loss = criterion(logits[:n_seed], batch.y[:n_seed])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_loss, val_pred, val_true = _evaluate_inductive(
            model=model,
            context_graph=val_context,
            input_mask=val_context.val_mask,
            criterion=criterion,
        )
        scheduler.step(val_loss)

        val_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0)) if len(val_true) else 0.0
        val_acc = float(accuracy_score(val_true, val_pred)) if len(val_true) else 0.0
        tr_loss = float(np.mean(train_losses)) if train_losses else 0.0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        logger.info(
            "[%s][seed=%d] epoch=%d train_loss=%.4f val_loss=%.4f val_f1=%.4f",
            model_type,
            seed,
            epoch,
            tr_loss,
            val_loss,
            val_f1,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_count += 1
            if patience_count >= EARLY_STOPPING_PATIENCE:
                logger.info("[%s][seed=%d] early stopping at epoch %d", model_type, seed, epoch)
                break

    elapsed = float(time.time() - start)
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    return model, elapsed, history, best_path


def _train_torch_transductive(
    model_type: str,
    train_data: Data,
    val_data: Data,
    num_classes: int,
    seed: int,
    max_epochs: int,
) -> tuple[nn.Module, float, dict[str, list[float]], Path]:
    set_seed(seed)
    hp = MODEL_HYPERPARAMS.get(model_type, {"lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": 0.3})

    model = get_model(
        model_type=model_type,
        num_features=int(train_data.x.shape[1]),
        num_classes=num_classes,
        dropout=hp["dropout"],
    ).to(DEVICE)

    class_counts = torch.bincount(train_data.y, minlength=num_classes).float().clamp(min=1.0)
    class_weights = (1.0 / class_counts).to(DEVICE)
    class_weights = class_weights / class_weights.sum()

    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=LR_PATIENCE, factor=LR_FACTOR)

    train_loader = DataLoader([train_data], batch_size=BATCH_SIZE, shuffle=True)

    best_val_loss = float("inf")
    patience_count = 0
    best_path = get_model_path(model_type=model_type, seed=seed)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, edge_weight=getattr(batch, "edge_weight", None))
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_loss, val_pred = _evaluate_torch_fullgraph(model=model, data=val_data, criterion=criterion)
        val_true = val_data.y.cpu().numpy()
        val_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
        val_acc = float(accuracy_score(val_true, val_pred))
        scheduler.step(val_loss)

        tr_loss = float(np.mean(train_losses)) if train_losses else 0.0
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        logger.info(
            "[%s][seed=%d] epoch=%d train_loss=%.4f val_loss=%.4f val_f1=%.4f",
            model_type,
            seed,
            epoch,
            tr_loss,
            val_loss,
            val_f1,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_count += 1
            if patience_count >= EARLY_STOPPING_PATIENCE:
                logger.info("[%s][seed=%d] early stopping at epoch %d", model_type, seed, epoch)
                break

    elapsed = float(time.time() - start)
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    return model, elapsed, history, best_path


def _apply_smote_train_only(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE to training data ONLY.

    Val and test splits are NEVER passed to this function.
    This is a hard invariant: synthetic samples must not contaminate evaluation.

    If imbalanced-learn is not installed or a class has fewer than 2 samples,
    falls back to returning the original arrays unchanged (with a warning).
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        logger.warning(
            "imbalanced-learn not installed — SMOTE skipped. "
            "Install with: pip install imbalanced-learn"
        )
        return x_train, y_train

    counts = np.bincount(y_train)
    min_count = int(counts[counts > 0].min())
    if min_count < 2:
        logger.warning(
            "SMOTE skipped: minority class has only %d sample(s). "
            "Need at least 2 per class.",
            min_count,
        )
        return x_train, y_train

    # k_neighbors must be < min_count
    k_neighbors = min(5, min_count - 1)
    smote = SMOTE(random_state=seed, k_neighbors=k_neighbors)
    try:
        x_resampled, y_resampled = smote.fit_resample(x_train, y_train)
        logger.info(
            "SMOTE applied to training split only: %d → %d samples",
            len(y_train),
            len(y_resampled),
        )
        return x_resampled, y_resampled
    except Exception as exc:
        logger.warning("SMOTE failed (%s) — using original training data.", exc)
        return x_train, y_train


def _build_tree_model(model_type: str, seed: int, num_classes: int):
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        )

    if model_type == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError("xgboost is required for model_type=xgboost") from exc
        return XGBClassifier(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            objective="multi:softprob",
            num_class=num_classes,
            n_jobs=4,
            eval_metric="mlogloss",
        )

    if model_type == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RuntimeError("lightgbm is required for model_type=lightgbm") from exc
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            random_state=seed,
            objective="multiclass",
            n_jobs=4,
        )

    raise ValueError(f"Unsupported tree model_type '{model_type}'")


def _save_model_manifest(
    model_type: str,
    seed: int,
    dataset: str,
    eval_mode: str,
    num_features: int,
    class_names: list[str],
    split_mode: str,
    window_size: int,
    model_path: Path,
) -> None:
    cfg = get_dataset_config(dataset)
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "model_type": model_type,
        "seed": seed,
        "dataset": dataset,
        "eval_mode": eval_mode,
        "num_features": num_features,
        "class_names": class_names,
        "split_mode": split_mode,
        "window_size": window_size,
        "model_path": str(model_path),
        "feature_names_path": str(cfg["feature_names_path"]),
    }
    manifest_path = get_model_manifest_path(model_type=model_type, seed=seed)
    with open(manifest_path, "w", encoding="utf-8") as file_obj:
        json.dump(manifest, file_obj, indent=2)


def train_one_model(
    model_type: str,
    seed: int,
    dataset: str = "unsw_nb15",
    eval_mode: str = "inductive",
    split_mode: str = "time",
    window_size: int = 30,
    max_epochs: int = MAX_EPOCHS_DEFAULT,
) -> dict:
    """Train one model and persist run metrics for significance analysis."""
    logger.info(
        "Training model=%s seed=%d dataset=%s eval_mode=%s split_mode=%s",
        model_type,
        seed,
        dataset,
        eval_mode,
        split_mode,
    )

    model_type = model_type.lower().strip()
    cfg = get_dataset_config(dataset)
    class_names = _normalize_class_names(cfg["class_names"])
    num_classes = int(cfg["num_classes"])

    train_seconds = 0.0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}

    if eval_mode == "inductive":
        graph = load_unified_graph(dataset)
        num_features = int(graph.x.shape[1])

        if model_type in TORCH_MODEL_TYPES:
            model, train_seconds, history, model_path = _train_torch_inductive(
                model_type=model_type,
                graph=graph,
                num_classes=num_classes,
                seed=seed,
                max_epochs=max_epochs,
            )
            test_context = build_inductive_context_graph(graph, target_mask=graph.test_mask)
            _, preds, y_test = _evaluate_inductive(
                model=model,
                context_graph=test_context,
                input_mask=test_context.test_mask,
                criterion=None,
            )
        elif model_type in SKLEARN_MODEL_TYPES:
            set_seed(seed)
            model = _build_tree_model(model_type=model_type, seed=seed, num_classes=num_classes)

            x_train = graph.x[graph.train_mask].cpu().numpy()
            y_train = graph.y[graph.train_mask].cpu().numpy()
            x_test = graph.x[graph.test_mask].cpu().numpy()
            y_test = graph.y[graph.test_mask].cpu().numpy()

            # SMOTE applied to training split ONLY — val/test are never touched
            x_train, y_train = _apply_smote_train_only(x_train, y_train, seed=seed)

            start = time.time()
            model.fit(x_train, y_train)
            train_seconds = float(time.time() - start)
            preds = model.predict(x_test)

            model_path = get_model_path(model_type=model_type, seed=seed)
            joblib.dump(model, model_path)
        else:
            raise ValueError(f"Unsupported model_type '{model_type}'")

    elif eval_mode == "transductive":
        train_data, val_data, test_data = load_splits(window_size=window_size, split_mode=split_mode)
        num_features = int(train_data.x.shape[1])

        if model_type in TORCH_MODEL_TYPES:
            model, train_seconds, history, model_path = _train_torch_transductive(
                model_type=model_type,
                train_data=train_data,
                val_data=val_data,
                num_classes=num_classes,
                seed=seed,
                max_epochs=max_epochs,
            )
            _, preds = _evaluate_torch_fullgraph(model=model, data=test_data, criterion=None)
            y_test = test_data.y.cpu().numpy()
        elif model_type in SKLEARN_MODEL_TYPES:
            set_seed(seed)
            model = _build_tree_model(model_type=model_type, seed=seed, num_classes=num_classes)
            x_train = train_data.x.cpu().numpy()
            y_train = train_data.y.cpu().numpy()
            x_test = test_data.x.cpu().numpy()
            y_test = test_data.y.cpu().numpy()

            # SMOTE applied to training split ONLY — val/test are never touched
            x_train, y_train = _apply_smote_train_only(x_train, y_train, seed=seed)

            start = time.time()
            model.fit(x_train, y_train)
            train_seconds = float(time.time() - start)
            preds = model.predict(x_test)

            model_path = get_model_path(model_type=model_type, seed=seed)
            joblib.dump(model, model_path)
        else:
            raise ValueError(f"Unsupported model_type '{model_type}'")
    else:
        raise ValueError("eval_mode must be one of: inductive, transductive")

    metrics = summarize_metrics(y_test, preds, class_names=class_names)
    run_metrics = {
        "artifact_version": ARTIFACT_VERSION,
        "model": model_type,
        "seed": seed,
        "dataset": dataset,
        "eval_mode": eval_mode,
        "split_mode": split_mode,
        "window_size": window_size,
        "overall_f1": round(metrics["overall_f1"], 6),
        "bot_f1": round(metrics["bot_f1"], 6),
        "webattack_f1": round(metrics["webattack_f1"], 6),
        "accuracy": round(metrics["accuracy"], 6),
        "training_time_seconds": round(train_seconds, 3),
        "y_true": y_test.tolist(),
        "y_pred": preds.tolist(),
    }

    run_path = get_run_metrics_path(
        model_type=model_type,
        seed=seed,
        split_mode=split_mode,
        window_size=window_size,
    )
    with open(run_path, "w", encoding="utf-8") as file_obj:
        json.dump(run_metrics, file_obj, indent=2)

    if history["train_loss"]:
        hist_path = Path("results") / f"train_history_{model_type}_seed{seed}_{dataset}_{eval_mode}_{split_mode}.joblib"
        joblib.dump(history, hist_path)

    _save_model_manifest(
        model_type=model_type,
        seed=seed,
        dataset=dataset,
        eval_mode=eval_mode,
        num_features=num_features,
        class_names=class_names,
        split_mode=split_mode,
        window_size=window_size,
        model_path=model_path,
    )

    logger.info("Saved model artifact -> %s", model_path)
    logger.info("Saved run metrics   -> %s", run_path)
    return run_metrics


def parse_seeds(seed: int, seeds_arg: str | None) -> list[int]:
    if not seeds_arg:
        return [seed]
    parsed: list[int] = []
    for raw in seeds_arg.split(","):
        raw = raw.strip()
        if raw:
            parsed.append(int(raw))
    return parsed or [seed]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models for encrypted traffic classification")
    parser.add_argument("--model_type", type=str, default="gnn", choices=["all", *ALL_MODEL_TYPES])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="unsw_nb15", choices=["unsw_nb15", "cicids2017"])
    parser.add_argument("--eval_mode", type=str, default="inductive", choices=["inductive", "transductive"])
    parser.add_argument("--split_mode", type=str, default="time", choices=["random", "time", "host"])
    parser.add_argument("--window_size", type=int, default=30)
    parser.add_argument("--max_epochs", type=int, default=MAX_EPOCHS_DEFAULT)
    args = parser.parse_args()

    model_types = list(ALL_MODEL_TYPES) if args.model_type == "all" else [args.model_type]
    seeds = parse_seeds(args.seed, args.seeds)

    all_runs: list[dict] = []
    for model_type in model_types:
        for seed in seeds:
            try:
                all_runs.append(
                    train_one_model(
                        model_type=model_type,
                        seed=seed,
                        dataset=args.dataset,
                        eval_mode=args.eval_mode,
                        split_mode=args.split_mode,
                        window_size=args.window_size,
                        max_epochs=args.max_epochs,
                    )
                )
            except RuntimeError as exc:
                logger.warning("Skipping model=%s seed=%d: %s", model_type, seed, exc)
                if args.model_type != "all":
                    raise

    if all_runs:
        logger.info("Training complete. %d run artifact(s) written.", len(all_runs))
    else:
        logger.warning("No runs completed.")


if __name__ == "__main__":
    main()