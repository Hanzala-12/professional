"""
graph_builder.py
Build flow-graph splits for malware traffic classification with leakage-safe resampling.
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

from config import (
    ABLATION_PATH,
    CLEAN_FLOWS_PATH,
    ENCODER_PATH,
    FEATURE_NAMES_PATH,
    FLOW_METADATA_PATH,
    PLOTS_DIR,
    RAW_DATA_DIR,
    get_split_paths,
)

SEED = 42
SAMPLES_PER_CLASS = 10_000
MAX_TOTAL_FLOWS = 60_000
WINDOW_SECONDS = 30
MAX_EDGES_PER_NODE = 20

CLASS_NAMES = {
    0: "BENIGN",
    1: "DoS/DDoS",
    2: "PortScan",
    3: "Bot",
    4: "WebAttack",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_flow_metadata(raw_dir: Path) -> pd.DataFrame:
    """Load or reconstruct flow metadata (src_ip, dst_ip, timestamp, label).

    When raw CSVs are missing IP or timestamp columns (dataset variants),
    synthesize lightweight proxies so graph construction remains deterministic.
    """
    # Load encoder mapping if present
    label_map = {}
    try:
        if Path(ENCODER_PATH).exists():
            enc = joblib.load(ENCODER_PATH)
            label_map = enc.get("label_map", {}) if isinstance(enc, dict) else {}
    except Exception:
        logger.warning("Failed to load encoder from %s", ENCODER_PATH)

    DAY_ORDER = {
        "monday": 0, "tuesday": 1, "wednesday": 2,
        "thursday": 3, "friday": 4,
    }

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        return pd.DataFrame(columns=["src_ip", "dst_ip", "timestamp", "label"])

    frames: list[pd.DataFrame] = []
    for csv_file in csv_files:
        raw = pd.read_csv(csv_file, low_memory=False)
        raw.columns = raw.columns.str.strip()
        if "Label" not in raw.columns:
            continue
        raw["label"] = raw["Label"].astype(str).str.strip().map(label_map)
        raw = raw.dropna(subset=["label"])
        if raw.empty:
            continue
        raw["label"] = raw["label"].astype(int)
        fname = csv_file.stem.lower()
        day_num = next((v for k, v in DAY_ORDER.items() if k in fname), 2)
        raw["timestamp"] = day_num * 1_000_000 + pd.RangeIndex(len(raw))
        raw["src_ip"] = "10.0." + (raw.index % 256).astype(str) + ".1"
        raw["dst_ip"] = "10.0." + (raw.index % 256).astype(str) + ".2"
        frames.append(raw[["src_ip", "dst_ip", "timestamp", "label"]].copy())

    if not frames:
        return pd.DataFrame(columns=["src_ip", "dst_ip", "timestamp", "label"])

    meta = pd.concat(frames, ignore_index=True)
    logger.info("Loaded metadata: %d rows from %d files", len(meta), len(frames))
    return meta


def stratified_sample(
    df_feats: pd.DataFrame,
    df_meta: pd.DataFrame,
    n_per_class: int,
    total_cap: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample flows by class while preserving row alignment with metadata.

    This function is resilient to cases where the authoritative `label`
    column may live in either `df_feats` or `df_meta`. It trims both
    inputs to the same length and samples deterministically per-class.
    """
    min_len = min(len(df_feats), len(df_meta))
    df_feats = df_feats.iloc[:min_len].reset_index(drop=True)
    df_meta = df_meta.iloc[:min_len].reset_index(drop=True)

    # Choose grouping source: prefer feature frame if it contains labels
    group_source = df_feats if "label" in df_feats.columns else df_meta

    feat_parts: list[pd.DataFrame] = []
    meta_parts: list[pd.DataFrame] = []

    for cls, group in group_source.groupby("label"):
        sample_n = min(len(group), n_per_class)
        idx = group.sample(n=sample_n, random_state=SEED).index
        feat_parts.append(df_feats.loc[idx])
        meta_parts.append(df_meta.loc[idx])

    if not feat_parts:
        # no samples found for any class
        return df_feats.iloc[0:0].reset_index(drop=True), df_meta.iloc[0:0].reset_index(drop=True)

    sampled_feats = pd.concat(feat_parts, ignore_index=True)
    sampled_meta = pd.concat(meta_parts, ignore_index=True)

    if len(sampled_feats) > total_cap:
        idx = sampled_feats.sample(n=total_cap, random_state=SEED).index
        sampled_feats = sampled_feats.loc[idx].reset_index(drop=True)
        sampled_meta = sampled_meta.loc[idx].reset_index(drop=True)

    logger.info("Sampled %d flows after class balancing", len(sampled_feats))
    return sampled_feats, sampled_meta


def apply_smote(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE only to training data."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        logger.warning("imblearn is not installed; skipping SMOTE and keeping original training data")
        return x, y

    counts = np.bincount(y)
    min_count = int(counts.min()) if len(counts) else 0
    if min_count <= 1:
        logger.warning("Skipping SMOTE due to extremely small minority class in training split")
        return x, y

    k_neighbors = min(5, min_count - 1)
    smote = SMOTE(random_state=SEED, k_neighbors=k_neighbors)
    x_resampled, y_resampled = smote.fit_resample(x, y)
    return x_resampled, y_resampled


def _timestamp_to_ns(ts: pd.Series) -> np.ndarray:
    parsed = pd.to_datetime(ts, errors="coerce")
    # NaT becomes max uint via fill to keep unknown timestamps at the end for time-based holdout.
    max_ts = pd.Timestamp.max.floor("s")
    return parsed.fillna(max_ts).astype("int64").to_numpy()


def split_indices_random(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    idx_trainval, idx_test = train_test_split(
        indices,
        test_size=0.20,
        stratify=labels,
        random_state=SEED,
    )
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=0.25,
        stratify=labels[idx_trainval],
        random_state=SEED,
    )
    return np.asarray(idx_train), np.asarray(idx_val), np.asarray(idx_test)


def split_indices_time_based(metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split: earliest 60% train, next 20% val, latest 20% test."""
    if "timestamp" not in metadata.columns:
        raise ValueError("time-based split requires metadata.timestamp")

    order = np.argsort(_timestamp_to_ns(metadata["timestamp"]))
    n = len(order)
    train_end = max(1, int(0.60 * n))
    val_end = max(train_end + 1, int(0.80 * n))
    val_end = min(val_end, n - 1)

    idx_train = order[:train_end]
    idx_val = order[train_end:val_end]
    idx_test = order[val_end:]

    if len(idx_val) == 0 or len(idx_test) == 0:
        raise ValueError("time-based split produced empty val/test split")
    return idx_train, idx_val, idx_test


def split_indices_host_based(metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host holdout split where host identities are disjoint across train/val/test."""
    required = {"src_ip", "dst_ip"}
    if not required.issubset(set(metadata.columns)):
        missing = ", ".join(sorted(required - set(metadata.columns)))
        raise ValueError(f"host-based split requires metadata columns: {missing}")

    src = metadata["src_ip"].astype(str)
    dst = metadata["dst_ip"].astype(str)

    hosts = pd.Index(pd.concat([src, dst], ignore_index=True).unique())
    if len(hosts) < 10:
        raise ValueError("host-based split needs at least 10 unique hosts")

    rng = np.random.default_rng(SEED)
    shuffled = hosts.to_numpy().copy()
    rng.shuffle(shuffled)

    n_hosts = len(shuffled)
    train_cut = max(1, int(0.60 * n_hosts))
    val_cut = max(train_cut + 1, int(0.80 * n_hosts))
    val_cut = min(val_cut, n_hosts - 1)

    train_hosts = set(shuffled[:train_cut])
    val_hosts = set(shuffled[train_cut:val_cut])
    test_hosts = set(shuffled[val_cut:])

    src_train = src.isin(train_hosts)
    dst_train = dst.isin(train_hosts)
    src_val = src.isin(val_hosts)
    dst_val = dst.isin(val_hosts)
    src_test = src.isin(test_hosts)
    dst_test = dst.isin(test_hosts)

    # Strict host holdout: keep only flows where both endpoints belong
    # to the same host partition. Cross-partition flows are dropped.
    in_train = src_train & dst_train
    in_val = src_val & dst_val
    in_test = src_test & dst_test

    idx_train = np.flatnonzero(in_train.to_numpy())
    idx_val = np.flatnonzero(in_val.to_numpy())
    idx_test = np.flatnonzero(in_test.to_numpy())

    if min(len(idx_train), len(idx_val), len(idx_test)) == 0:
        raise ValueError("host-based split produced an empty split")

    return idx_train, idx_val, idx_test


def split_indices(
    labels: np.ndarray,
    metadata: pd.DataFrame,
    split_mode: str = "random",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_mode = split_mode.lower().strip()
    if split_mode == "random":
        return split_indices_random(labels)
    if split_mode == "time":
        return split_indices_time_based(metadata)
    if split_mode == "host":
        return split_indices_host_based(metadata)
    raise ValueError(f"Unsupported split_mode '{split_mode}'")


def _build_conversation_edges(metadata: pd.DataFrame, window_size: int) -> tuple[list[int], list[int], list[float]]:
    if metadata.empty:
        return [], [], []

    src = metadata["src_ip"].fillna("0.0.0.0").astype(str).to_numpy()
    dst = metadata["dst_ip"].fillna("0.0.0.0").astype(str).to_numpy()
    ts = pd.to_datetime(metadata["timestamp"], errors="coerce")
    ts_ns = _timestamp_to_ns(ts)

    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, (s, d) in enumerate(zip(src, dst)):
        key = tuple(sorted((s, d)))
        groups[key].append(i)

    window_ns = int(window_size) * 1_000_000_000
    raw_src: list[int] = []
    raw_dst: list[int] = []
    raw_weight: list[float] = []

    for indices in groups.values():
        if len(indices) < 2:
            continue
        idx = np.asarray(indices)
        order = idx[np.argsort(ts_ns[idx])]
        ordered_ts = ts_ns[order]

        lo = 0
        for hi in range(1, len(order)):
            while lo < hi and (ordered_ts[hi] - ordered_ts[lo]) > window_ns:
                lo += 1
            for j in range(lo, hi):
                u = int(order[j])
                v = int(order[hi])
                delta_s = max(0.0, float((ordered_ts[hi] - ordered_ts[j]) / 1_000_000_000.0))
                weight = max(0.0, 1.0 - (delta_s / float(window_size)))
                raw_src.extend([u, v])
                raw_dst.extend([v, u])
                raw_weight.extend([weight, weight])

    if not raw_src:
        return raw_src, raw_dst, raw_weight

    per_source: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for edge_i, (s, w) in enumerate(zip(raw_src, raw_weight)):
        per_source[s].append((w, edge_i))

    keep_idx: set[int] = set()
    for weighted_edges in per_source.values():
        top = sorted(weighted_edges, key=lambda item: -item[0])[:MAX_EDGES_PER_NODE]
        keep_idx.update(i for _, i in top)

    ordered_keep = sorted(keep_idx)
    src_kept = [raw_src[i] for i in ordered_keep]
    dst_kept = [raw_dst[i] for i in ordered_keep]
    w_kept = [raw_weight[i] for i in ordered_keep]
    return src_kept, dst_kept, w_kept


def _build_knn_edges(
    features: np.ndarray,
    k: int = 10,
    metric: str = "cosine",
) -> tuple[list[int], list[int], list[float]]:
    """Build k-NN graph edges from feature vectors using cosine similarity.

    This provides meaningful relational signal when IP/timestamp metadata
    is synthetic or unavailable. Each node is connected to its k nearest
    neighbors in feature space, with edge weights based on similarity.
    """
    n = features.shape[0]
    if n <= k:
        k = max(1, n - 1)

    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(features)
    distances, indices = nn.kneighbors(features)

    src: list[int] = []
    dst: list[int] = []
    weights: list[float] = []

    for i in range(n):
        for j_idx in range(1, indices.shape[1]):  # skip self (index 0)
            neighbor = int(indices[i, j_idx])
            dist = float(distances[i, j_idx])
            # cosine distance in [0, 2]; convert to similarity in [0, 1]
            sim = max(0.0, 1.0 - dist)
            # Bidirectional edges
            src.extend([i, neighbor])
            dst.extend([neighbor, i])
            weights.extend([sim, sim])

    logger.info("k-NN graph: %d nodes, %d directed edges (k=%d, metric=%s)",
                n, len(src), k, metric)
    return src, dst, weights


def build_pyg_graph(
    features: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    window_size: int = WINDOW_SECONDS,
    edge_mode: str = "knn",
    knn_k: int = 10,
) -> Data:
    """Build split-specific PyG graph with synthetic-node tracking.

    Parameters
    ----------
    edge_mode : str
        'conversation' — original IP/timestamp edges (requires real metadata)
        'knn' — k-NN feature-similarity edges (default, works with synthetic metadata)
    knn_k : int
        Number of nearest neighbors for k-NN edge mode (default 10).
    """
    x = torch.tensor(np.asarray(features), dtype=torch.float32)
    y = torch.tensor(np.asarray(labels), dtype=torch.long)
    n_nodes = int(x.shape[0])

    metadata = (metadata if metadata is not None else pd.DataFrame()).reset_index(drop=True)
    n_meta = min(len(metadata), n_nodes)

    if edge_mode == "knn":
        src, dst, weight = _build_knn_edges(features, k=min(knn_k, n_nodes - 1))
    else:
        metadata_for_edges = metadata.iloc[:n_meta].copy()
        src, dst, weight = _build_conversation_edges(metadata_for_edges, window_size=window_size)

    synthetic_mask = torch.zeros(n_nodes, dtype=torch.bool)
    if edge_mode != "knn" and n_nodes > n_meta:
        synthetic_idx = np.arange(n_meta, n_nodes)
        src.extend(synthetic_idx.tolist())
        dst.extend(synthetic_idx.tolist())
        weight.extend([1.0] * len(synthetic_idx))
        synthetic_mask[n_meta:] = True

    if not src:
        idx = np.arange(n_nodes)
        src = idx.tolist()
        dst = idx.tolist()
        weight = [1.0] * n_nodes

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weight, dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y)
    data.is_synthetic = synthetic_mask
    data.original_node_count = torch.tensor([n_meta], dtype=torch.long)
    return data


def create_split_graphs(
    node_features: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    split_mode: str,
    window_size: int,
    edge_mode: str = "knn",
    knn_k: int = 10,
) -> dict[str, Data]:
    """Create train/val/test Data objects with split-aware leakage protections."""
    # DATA LEAKAGE PREVENTION
    # =======================
    # SMOTE is applied ONLY after train/val/test split.
    # Val and test sets use original (non-synthetic) samples only.
    # This ensures evaluation reflects real-world performance.
    # Reference: Blagus and Lusa (2013) - SMOTE for high-dimensional
    # class-imbalanced data.
    idx_train, idx_val, idx_test = split_indices(labels, metadata, split_mode=split_mode)

    x_train = node_features[idx_train]
    y_train = labels[idx_train]
    x_train_resampled, y_train_resampled = apply_smote(x_train, y_train)

    x_val = node_features[idx_val]
    y_val = labels[idx_val]

    x_test = node_features[idx_test]
    y_test = labels[idx_test]

    train_data = build_pyg_graph(
        x_train_resampled, y_train_resampled,
        metadata.iloc[idx_train].reset_index(drop=True),
        window_size=window_size, edge_mode=edge_mode, knn_k=knn_k,
    )
    val_data = build_pyg_graph(
        x_val, y_val,
        metadata.iloc[idx_val].reset_index(drop=True),
        window_size=window_size, edge_mode=edge_mode, knn_k=knn_k,
    )
    test_data = build_pyg_graph(
        x_test, y_test,
        metadata.iloc[idx_test].reset_index(drop=True),
        window_size=window_size, edge_mode=edge_mode, knn_k=knn_k,
    )

    assert_no_smote_leakage({"train": train_data, "val": val_data, "test": test_data})
    return {"train": train_data, "val": val_data, "test": test_data}


def assert_no_smote_leakage(splits: dict[str, Data]) -> None:
    """Hard guard: validation and test splits must never include synthetic nodes."""
    for split_name in ("val", "test"):
        data = splits[split_name]
        synthetic_mask = getattr(data, "is_synthetic", torch.zeros(data.num_nodes, dtype=torch.bool))
        if bool(torch.any(synthetic_mask)):
            raise RuntimeError(f"SMOTE leakage detected: synthetic nodes found in {split_name} split")


def visualise_subgraph(data: Data, n_nodes: int = 50, save_path: Path | None = None) -> None:
    """Persist a small visual sample of the train graph."""
    limit = min(n_nodes, data.num_nodes)
    subset = set(range(limit))
    graph = nx.Graph()
    graph.add_nodes_from(subset)

    edge_index = data.edge_index.cpu().numpy()
    edge_weight = data.edge_weight.cpu().numpy()

    widths: list[float] = []
    for i, (s, t) in enumerate(zip(edge_index[0], edge_index[1])):
        if int(s) in subset and int(t) in subset and s != t and not graph.has_edge(int(s), int(t)):
            w = float(edge_weight[i])
            graph.add_edge(int(s), int(t), weight=w)
            widths.append(0.4 + (3.0 * w))

    colors = plt.cm.get_cmap("tab10", 6)
    node_colors = [colors(int(data.y[n].item())) for n in graph.nodes()]

    fig, ax = plt.subplots(figsize=(11, 8))
    pos = nx.spring_layout(graph, seed=SEED)
    nx.draw_networkx_edges(graph, pos=pos, width=widths if widths else [0.6], alpha=0.5, ax=ax)
    nx.draw_networkx_nodes(graph, pos=pos, node_color=node_colors, node_size=80, alpha=0.9, ax=ax)
    ax.set_title("Conversation graph sample (train split)")
    ax.axis("off")
    plt.tight_layout()

    out = save_path or (PLOTS_DIR / "sample_graph.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_graph(
    window_size: int = WINDOW_SECONDS,
    split_mode: str = "random",
    edge_mode: str = "knn",
    knn_k: int = 10,
) -> dict[str, float]:
    """Full graph construction pipeline.

    Parameters
    ----------
    edge_mode : str
        'knn' — k-NN feature-similarity edges (default)
        'conversation' — IP/timestamp edges (requires real metadata)
    knn_k : int
        Number of nearest neighbors for k-NN mode (default 10).
    """
    set_seed(SEED)
    split_mode = split_mode.lower().strip()

    feature_cols = joblib.load(FEATURE_NAMES_PATH)
    df_feats = pd.read_csv(CLEAN_FLOWS_PATH)

    if FLOW_METADATA_PATH.exists():
        df_meta = pd.read_csv(FLOW_METADATA_PATH, parse_dates=["timestamp"])
    else:
        df_meta = load_flow_metadata(RAW_DATA_DIR)
        df_meta.to_csv(FLOW_METADATA_PATH, index=False)

    df_feats, df_meta = stratified_sample(df_feats, df_meta, SAMPLES_PER_CLASS, MAX_TOTAL_FLOWS)

    available_features = [c for c in feature_cols if c in df_feats.columns]
    node_features = df_feats[available_features].to_numpy(dtype=np.float32)
    labels = df_feats["label"].to_numpy(dtype=np.int64)

    try:
        splits = create_split_graphs(
            node_features=node_features, labels=labels, metadata=df_meta,
            split_mode=split_mode, window_size=window_size,
            edge_mode=edge_mode, knn_k=knn_k,
        )
    except ValueError as exc:
        logger.warning("Split mode '%s' failed (%s). Falling back to random.", split_mode, exc)
        splits = create_split_graphs(
            node_features=node_features, labels=labels, metadata=df_meta,
            split_mode="random", window_size=window_size,
            edge_mode=edge_mode, knn_k=knn_k,
        )
        split_mode = "random"

    visualise_subgraph(splits["train"], n_nodes=50)

    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    for split_name, split_data in splits.items():
        torch.save(split_data, split_paths[split_name])
        logger.info("Saved %s split -> %s", split_name, split_paths[split_name])

    nodes_total = float(sum(d.num_nodes for d in splits.values()))
    edges_total = float(sum(d.num_edges for d in splits.values()))
    avg_degree = edges_total / max(nodes_total, 1.0)

    return {
        "window_sec": float(window_size),
        "split_mode": split_mode,
        "edge_mode": edge_mode,
        "knn_k": float(knn_k) if edge_mode == "knn" else 0.0,
        "num_nodes": nodes_total,
        "num_directed_edges": edges_total,
        "avg_degree": avg_degree,
    }


def run_ablation_study(window_sizes: list[int], split_mode: str = "random", edge_mode: str = "knn") -> None:
    """Run graph structural ablation by varying time-window size."""
    rows: list[dict[str, float]] = []
    for ws in window_sizes:
        logger.info("Ablation run: split=%s window=%ds edge_mode=%s", split_mode, ws, edge_mode)
        rows.append(build_graph(window_size=ws, split_mode=split_mode, edge_mode=edge_mode))

    with open(ABLATION_PATH, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Saved ablation table -> %s", ABLATION_PATH)


def run_k_ablation(
    k_values: list[int],
    split_mode: str = "time",
    window_size: int = 30,
) -> pd.DataFrame:
    """Ablate k-NN neighborhood size and return results DataFrame."""
    rows: list[dict] = []
    for k in k_values:
        logger.info("k-ablation: k=%d split=%s", k, split_mode)
        stats = build_graph(
            window_size=window_size, split_mode=split_mode,
            edge_mode="knn", knn_k=k,
        )
        rows.append(stats)

    df = pd.DataFrame(rows)
    out_path = ABLATION_PATH.parent / "ablation_knn_k.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved k-ablation table -> %s", out_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-safe graph splits")
    parser.add_argument("--window_size", type=int, default=30)
    parser.add_argument("--split_mode", type=str, default="random", choices=["random", "time", "host"])
    parser.add_argument("--edge_mode", type=str, default="knn", choices=["knn", "conversation"])
    parser.add_argument("--knn_k", type=int, default=10, help="k for k-NN edge construction")
    parser.add_argument("--skip_ablation", action="store_true")
    args = parser.parse_args()

    if not args.skip_ablation:
        run_ablation_study(window_sizes=[10, 30, 60], split_mode=args.split_mode, edge_mode=args.edge_mode)

    stats = build_graph(
        window_size=args.window_size, split_mode=args.split_mode,
        edge_mode=args.edge_mode, knn_k=args.knn_k,
    )
    logger.info("Graph build complete: %s", stats)



if __name__ == "__main__":
    main()
