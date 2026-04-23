"""
train.py
Training pipeline for graph and tabular baselines with multi-seed metrics artifacts.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import (
    ALL_MODEL_TYPES,
    ARTIFACT_VERSION,
    CLASS_NAMES,
    FEATURE_NAMES_PATH,
    ENCODER_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    PLOTS_DIR,
    RESULTS_DIR,
    RUNS_DIR,
    SKLEARN_MODEL_TYPES,
    TORCH_MODEL_TYPES,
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
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
LR_PATIENCE = 4
LR_FACTOR = 0.5

# Per-model hyperparameters — TabTransformer needs lower LR to avoid early collapse
MODEL_HYPERPARAMS: dict[str, dict] = {
    "gnn":            {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3},
    "mlp":            {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3},
    "cnn1d":          {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2},
    "tabtransformer": {"lr": 3e-4, "weight_decay": 5e-5, "dropout": 0.2},
}

# CLASS_NAMES imported from config — single source of truth (5 classes, Infiltration excluded)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(y: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    counts = torch.bincount(y, minlength=num_classes).float().clamp(min=1.0)
    weights = 1.0 / counts
    return weights / weights.sum()


def binary_class_f1(y_true: np.ndarray, y_pred: np.ndarray, class_idx: int) -> float:
    if class_idx not in np.unique(y_true):
        return 0.0
    return float(
        f1_score(y_true == class_idx, y_pred == class_idx, average="binary", zero_division=0)
    )


def summarize_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    # Robustly find indices for specific classes from CLASS_NAMES
    bot_idx = next((i for i, name in enumerate(CLASS_NAMES) if "bot" in name.lower()), 3)
    web_idx = next((i for i, name in enumerate(CLASS_NAMES) if "web" in name.lower()), 4)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "overall_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "bot_f1": binary_class_f1(y_true, y_pred, class_idx=bot_idx),
        "webattack_f1": binary_class_f1(y_true, y_pred, class_idx=web_idx),
    }


def load_splits(window_size: int, split_mode: str) -> tuple[Data, Data, Data]:
    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    train_data = torch.load(split_paths["train"])
    val_data = torch.load(split_paths["val"])
    test_data = torch.load(split_paths["test"])
    return train_data, val_data, test_data


def _evaluate_torch_model(model: nn.Module, data: Data, criterion: nn.Module | None = None) -> tuple[float, np.ndarray]:
    loader = DataLoader([data], batch_size=BATCH_SIZE, shuffle=False)
    model.eval()
    losses = []
    preds = []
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


def _train_torch_model(
    model_type: str,
    train_data: Data,
    val_data: Data,
    seed: int,
    max_epochs: int,
) -> tuple[nn.Module, float, dict[str, list[float]], Path]:
    set_seed(seed)
    hp = MODEL_HYPERPARAMS.get(model_type, {"lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": 0.3})
    # Prefer encoder-driven class count when available; otherwise fall back to config
    num_classes_local = NUM_CLASSES
    try:
        if Path(ENCODER_PATH).exists():
            enc = joblib.load(ENCODER_PATH)
            names = enc.get("class_names") if isinstance(enc, dict) else None
            if names:
                num_classes_local = len(names)
    except Exception:
        # fallback to observed labels in the training split
        try:
            num_classes_local = int(len(np.unique(train_data.y.cpu().numpy())))
        except Exception:
            num_classes_local = NUM_CLASSES

    model = get_model(
        model_type=model_type,
        num_features=train_data.x.shape[1],
        num_classes=num_classes_local,
        dropout=hp["dropout"],
    ).to(DEVICE)

    class_weights = compute_class_weights(train_data.y, num_classes=num_classes_local).to(DEVICE)
    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=LR_PATIENCE, factor=LR_FACTOR)

    train_loader = DataLoader([train_data], batch_size=BATCH_SIZE, shuffle=True)

    best_val_loss = float("inf")
    patience = 0
    best_path = get_model_path(model_type=model_type, seed=seed)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_f1": [],
        "val_acc": [],
    }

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

        val_loss, val_pred = _evaluate_torch_model(model, val_data, criterion=criterion)
        val_true = val_data.y.cpu().numpy()
        val_metrics = summarize_metrics(val_true, val_pred)

        scheduler.step(val_loss)

        tr_loss = float(np.mean(train_losses)) if train_losses else 0.0
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_metrics["overall_f1"])
        history["val_acc"].append(val_metrics["accuracy"])

        logger.info(
            "[%s][seed=%d] epoch=%d train_loss=%.4f val_loss=%.4f val_f1=%.4f",
            model_type,
            seed,
            epoch,
            tr_loss,
            val_loss,
            val_metrics["overall_f1"],
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience += 1
            if patience >= EARLY_STOPPING_PATIENCE:
                logger.info("[%s][seed=%d] early stopping at epoch %d", model_type, seed, epoch)
                break

    elapsed = float(time.time() - start)
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    return model, elapsed, history, best_path


def _build_tree_model(model_type: str, seed: int, num_classes: int = NUM_CLASSES):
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
    num_features: int,
    split_mode: str,
    window_size: int,
    model_path: Path,
) -> None:
    # Prefer encoder-driven class names for manifest when available
    class_names_local = CLASS_NAMES
    try:
        if Path(ENCODER_PATH).exists():
            enc = joblib.load(ENCODER_PATH)
            names = enc.get("class_names") if isinstance(enc, dict) else None
            if names:
                class_names_local = names
    except Exception:
        pass

    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "model_type": model_type,
        "seed": seed,
        "num_features": num_features,
        "class_names": class_names_local,
        "split_mode": split_mode,
        "window_size": window_size,
        "model_path": str(model_path),
        "feature_names_path": str(FEATURE_NAMES_PATH),
    }
    manifest_path = get_model_manifest_path(model_type=model_type, seed=seed)
    with open(manifest_path, "w", encoding="utf-8") as file_obj:
        json.dump(manifest, file_obj, indent=2)


def train_one_model(
    model_type: str,
    seed: int,
    split_mode: str,
    window_size: int,
    max_epochs: int = MAX_EPOCHS_DEFAULT,
) -> dict:
    """Train one model and persist run metrics for significance analysis."""
    train_data, val_data, test_data = load_splits(window_size=window_size, split_mode=split_mode)
    num_features = int(train_data.x.shape[1])

    logger.info(
        "Training model=%s seed=%d split_mode=%s window=%d",
        model_type,
        seed,
        split_mode,
        window_size,
    )

    if model_type in TORCH_MODEL_TYPES:
        model, train_seconds, history, model_path = _train_torch_model(
            model_type=model_type,
            train_data=train_data,
            val_data=val_data,
            seed=seed,
            max_epochs=max_epochs,
        )
        _, preds = _evaluate_torch_model(model, test_data, criterion=None)

        hist_path = RESULTS_DIR / f"train_history_{model_type}_seed{seed}_{split_mode}_w{window_size}.joblib"
        joblib.dump(history, hist_path)

    elif model_type in SKLEARN_MODEL_TYPES:
        set_seed(seed)
        # determine effective num_classes for tree models
        num_classes_local = NUM_CLASSES
        try:
            if Path(ENCODER_PATH).exists():
                enc = joblib.load(ENCODER_PATH)
                names = enc.get("class_names") if isinstance(enc, dict) else None
                if names:
                    num_classes_local = len(names)
        except Exception:
            try:
                combined = np.concatenate([
                    train_data.y.cpu().numpy(),
                    val_data.y.cpu().numpy(),
                    test_data.y.cpu().numpy(),
                ])
                num_classes_local = int(len(np.unique(combined)))
            except Exception:
                num_classes_local = NUM_CLASSES

        model = _build_tree_model(model_type=model_type, seed=seed, num_classes=num_classes_local)

        x_train = train_data.x.cpu().numpy()
        y_train = train_data.y.cpu().numpy()
        x_test = test_data.x.cpu().numpy()

        start = time.time()
        model.fit(x_train, y_train)
        train_seconds = float(time.time() - start)
        preds = model.predict(x_test)

        model_path = get_model_path(model_type=model_type, seed=seed)
        joblib.dump(model, model_path)

    else:
        raise ValueError(f"Unsupported model_type '{model_type}'")

    y_test = test_data.y.cpu().numpy()
    metrics = summarize_metrics(y_test, preds)
    run_metrics = {
        "artifact_version": ARTIFACT_VERSION,
        "model": model_type,
        "seed": seed,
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

    _save_model_manifest(
        model_type=model_type,
        seed=seed,
        num_features=num_features,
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
    parser.add_argument(
        "--model_type",
        type=str,
        default="gnn",
        choices=["all", *ALL_MODEL_TYPES],
        help="Model to train. Use 'all' for the full baseline set.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Single seed value")
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seed list (example: 42,43,44,45,46)",
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        default="random",
        choices=["random", "time", "host"],
        help="Evaluation split strategy",
    )
    parser.add_argument("--window_size", type=int, default=30, help="Graph edge window in seconds")
    parser.add_argument("--max_epochs", type=int, default=MAX_EPOCHS_DEFAULT, help="Max epochs for torch models")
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
