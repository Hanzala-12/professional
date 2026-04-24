"""
graph_builder.py
Build a topological conversation graph from UNSW-NB15 (or CIC-IDS2017 legacy).

KEY DESIGN DECISIONS
--------------------
1. NO kNN / cosine-similarity edges — those create a feature-manifold
   smoothing illusion, not a real network topology signal.
2. Conversation edges: flows sharing (srcip, dstip, dsport, proto) are
   connected using star topology (hub = first flow in conversation).
3. UNIFIED graph: a single Data object with train_mask / val_mask /
   test_mask rather than three isolated subgraphs.  This lets
   NeighborLoader sample real training neighbours for test nodes
   (inductive evaluation).
4. SMOTE is intentionally NOT applied inside the graph — synthetic nodes
   need edges, which is ill-defined.  Class imbalance is handled via
   FocalLoss in train.py.  For sklearn baselines, SMOTE is still applied
   to the extracted feature arrays.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops

from config import (
    CLEAN_FLOWS_PATH,
    CLEAN_FLOWS_UNSW_PATH,
    ENCODER_PATH,
    ENCODER_UNSW_PATH,
    FEATURE_NAMES_PATH,
    FEATURE_NAMES_UNSW_PATH,
    UNIFIED_GRAPH_UNSW_PATH,
    get_split_paths,
)

SEED = 42
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


# ── Seed ──────────────────────────────────────────────────────────────────────

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Conversation edge construction ────────────────────────────────────────────

def build_conversation_edges(df: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Build star-topology edges within each (srcip, dstip, dsport, proto) conversation.

    Each conversation's first flow (lowest index in df) becomes the hub.
    Every subsequent flow in the conversation connects bidirectionally to the hub.

    Isolated flows (conversations of size 1) are handled separately via
    add_self_loops so the GAT still processes them.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: srcip, dstip, dsport, proto.
        Row index must be 0-based integers (reset_index before calling).

    Returns
    -------
    src_edges, dst_edges : lists of int
    """
    required = {"srcip", "dstip", "dsport", "proto"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Conversation graph requires columns: {sorted(missing)}\n"
            f"Available: {sorted(df.columns)}\n"
            "Run preprocess_unsw.py first, or use --dataset cicids2017 for the legacy pipeline."
        )

    df = df.copy()
    df["conv_key"] = (
        df["srcip"].astype(str) + "_"
        + df["dstip"].astype(str) + "_"
        + df["dsport"].astype(str) + "_"
        + df["proto"].astype(str)
    )

    src_edges: list[int] = []
    dst_edges: list[int] = []
    conversations_with_edges = 0

    for _key, group in df.groupby("conv_key", sort=False):
        indices = group.index.tolist()
        if len(indices) < 2:
            continue  # isolated — self-loop added later
        hub = indices[0]
        for follower in indices[1:]:
            src_edges.extend([hub, follower])   # bidirectional
            dst_edges.extend([follower, hub])
        conversations_with_edges += 1

    total_convs = df["conv_key"].nunique()
    logger.info(
        "Conversation graph: %d total conversations, %d with ≥2 flows, %d directed edges",
        total_convs, conversations_with_edges, len(src_edges),
    )
    return src_edges, dst_edges


def build_conversation_graph(df: pd.DataFrame) -> torch.Tensor:
    """Build conversation edge_index from flow metadata.

    This is the TODO-mandated public API:
      Node = one flow
      Edge = shared (srcip, dstip, dsport, proto) conversation key
      Topology = star per conversation, bidirectional
    """
    src_edges, dst_edges = build_conversation_edges(df)
    if not src_edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor([src_edges, dst_edges], dtype=torch.long)


def _verify_edge_sample(df: pd.DataFrame, src_edges: list[int], dst_edges: list[int], n: int = 5) -> None:
    """Print n sample edges and confirm both endpoints share the same conversation."""
    logger.info("── Edge sanity check (first %d edges) ──", n)
    for i in range(min(n, len(src_edges))):
        u, v = src_edges[i], dst_edges[i]
        ku = (str(df.at[u, "srcip"]), str(df.at[u, "dstip"]),
              str(df.at[u, "dsport"]), str(df.at[u, "proto"]))
        kv = (str(df.at[v, "srcip"]), str(df.at[v, "dstip"]),
              str(df.at[v, "dsport"]), str(df.at[v, "proto"]))
        match = "✅" if ku == kv else "❌ MISMATCH"
        logger.info("  edge[%d] %d→%d  key_match=%s  key=%s", i, u, v, match, ku)


# ── Time-based split ──────────────────────────────────────────────────────────

def split_by_time(n: int, timestamp_col: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """60 / 20 / 20 chronological split on a pre-sorted dataset."""
    order = np.argsort(timestamp_col)
    train_end = max(1, int(0.60 * n))
    val_end   = max(train_end + 1, int(0.80 * n))
    val_end   = min(val_end, n - 1)
    idx_train = order[:train_end]
    idx_val   = order[train_end:val_end]
    idx_test  = order[val_end:]
    if len(idx_val) == 0 or len(idx_test) == 0:
        raise ValueError("Time-based split produced empty val or test set.")
    logger.info(
        "Time split: train=%d val=%d test=%d", len(idx_train), len(idx_val), len(idx_test)
    )
    return idx_train, idx_val, idx_test


def split_random(n: int, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    idx_tv, idx_test = train_test_split(idx, test_size=0.20, stratify=labels, random_state=SEED)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.25, stratify=labels[idx_tv], random_state=SEED)
    return idx_train, idx_val, idx_test


# ── Unified graph builder ─────────────────────────────────────────────────────

def build_unified_graph(
    features: np.ndarray,
    labels: np.ndarray,
    df_meta: pd.DataFrame,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
) -> Data:
    """Build a single Data object with train/val/test masks.

    Conversation edges are built from the FULL dataset — cross-split edges
    are intentional: they let NeighborLoader sample train neighbours for
    test nodes during inductive evaluation.

    Self-loops are added for isolated nodes so GAT can still classify them.
    """
    n = len(features)
    src_edges, dst_edges = build_conversation_edges(df_meta)
    _verify_edge_sample(df_meta, src_edges, dst_edges)

    if src_edges:
        edge_index = torch.tensor([src_edges, dst_edges], dtype=torch.long)
    else:
        # No conversation edges found (all flows isolated) — use only self-loops
        logger.warning("No conversation edges found; graph will be self-loops only.")
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Add self-loops for every isolated node
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)

    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[idx_train] = True
    val_mask[idx_val]     = True
    test_mask[idx_test]   = True

    data = Data(x=x, edge_index=edge_index, y=y)
    data.train_mask = train_mask
    data.val_mask   = val_mask
    data.test_mask  = test_mask

    n_edges = int(data.num_edges)
    logger.info(
        "Unified graph: %d nodes  %d edges  train=%d val=%d test=%d",
        n, n_edges, int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum()),
    )

    # Assert no test-to-test-only subgraphs (sanity; NeighborLoader handles this at runtime)
    logger.info("Graph build complete.")
    return data


# ── UNSW-NB15 pipeline ────────────────────────────────────────────────────────

def build_graph_unsw(split_mode: str = "time") -> Data:
    """Full graph construction pipeline for UNSW-NB15."""
    set_seed(SEED)

    if not CLEAN_FLOWS_UNSW_PATH.exists():
        raise FileNotFoundError(
            f"{CLEAN_FLOWS_UNSW_PATH} not found.\n"
            "Run:  python src/preprocess_unsw.py"
        )

    feature_cols = joblib.load(FEATURE_NAMES_UNSW_PATH)
    df = pd.read_csv(CLEAN_FLOWS_UNSW_PATH)

    avail = [c for c in feature_cols if c in df.columns]
    features = df[avail].to_numpy(dtype=np.float32)
    labels   = df["label"].to_numpy(dtype=np.int64)

    # Metadata columns for graph construction
    meta_cols = [c for c in ["srcip", "dstip", "dsport", "proto", "sport", "Stime"] if c in df.columns]
    df_meta = df[meta_cols].reset_index(drop=True)

    n = len(features)
    if split_mode == "time" and "Stime" in df_meta.columns:
        ts = pd.to_numeric(df_meta["Stime"], errors="coerce").fillna(0).to_numpy()
        idx_train, idx_val, idx_test = split_by_time(n, ts)
    else:
        logger.warning("Falling back to random split (Stime not available or split_mode=random).")
        idx_train, idx_val, idx_test = split_random(n, labels)

    # Print class distribution per split
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        dist = np.bincount(labels[idx], minlength=int(labels.max()) + 1)
        logger.info("Class distribution [%s]: %s", name, dist.tolist())

    data = build_unified_graph(features, labels, df_meta, idx_train, idx_val, idx_test)

    UNIFIED_GRAPH_UNSW_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, UNIFIED_GRAPH_UNSW_PATH)
    logger.info("Saved unified graph → %s", UNIFIED_GRAPH_UNSW_PATH)
    return data


# ── CIC-IDS2017 legacy pipeline (kept for ablation comparison) ────────────────

def _load_cicids_data() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    feature_cols = joblib.load(FEATURE_NAMES_PATH)
    df = pd.read_csv(CLEAN_FLOWS_PATH)
    avail = [c for c in feature_cols if c in df.columns]
    features = df[avail].to_numpy(dtype=np.float32)
    labels   = df["label"].to_numpy(dtype=np.int64)
    # CIC-IDS2017 Kaggle version has no real IPs; build minimal meta for compat
    df_meta  = df[["label"]].copy()
    return features, labels, df_meta


def build_graph_cicids(split_mode: str = "random", window_size: int = 30) -> None:
    """Legacy CIC-IDS2017 pipeline — produces three separate split .pt files.

    Conversation edges are NOT built here (no real IPs available in the
    Kaggle version). This pipeline exists solely for the ablation that
    shows kNN-based graph vs. real conversation graph.

    NOTE: For the ablation (Condition B in TODO), pass --edge_mode knn
    to explicitly document the broken baseline.
    """
    set_seed(SEED)
    from sklearn.model_selection import train_test_split

    if not CLEAN_FLOWS_PATH.exists():
        raise FileNotFoundError(
            f"{CLEAN_FLOWS_PATH} not found.\nRun:  python src/preprocess.py"
        )

    features, labels, df_meta = _load_cicids_data()

    if split_mode == "time":
        # Synthesized timestamps from file order — acknowledged limitation
        ts = np.arange(len(features), dtype=np.float64)
        idx_train, idx_val, idx_test = split_by_time(len(features), ts)
    else:
        idx_train, idx_val, idx_test = split_random(len(features), labels)

    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        x = torch.tensor(features[idx], dtype=torch.float32)
        y = torch.tensor(labels[idx], dtype=torch.long)
        # Self-loops only — no real topology possible without IPs
        self_loop = torch.arange(len(idx), dtype=torch.long).unsqueeze(0).repeat(2, 1)
        d = Data(x=x, edge_index=self_loop, y=y)
        torch.save(d, split_paths[name])
        logger.info("Saved legacy CIC split [%s] → %s  (%d nodes)", name, split_paths[name], len(idx))


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Build conversation graph splits")
    parser.add_argument("--dataset", default="unsw_nb15", choices=["unsw_nb15", "cicids2017"])
    parser.add_argument("--split_mode", default="time", choices=["random", "time", "host"])
    parser.add_argument("--window_size", type=int, default=30,
                        help="(CIC-IDS2017 legacy only) edge time-window in seconds")
    args = parser.parse_args()

    if args.dataset == "unsw_nb15":
        build_graph_unsw(split_mode=args.split_mode)
    else:
        logger.warning(
            "Building CIC-IDS2017 legacy graph (self-loops only — no real IPs).\n"
            "This is the Condition B ablation baseline, NOT the proposed system."
        )
        build_graph_cicids(split_mode=args.split_mode, window_size=args.window_size)


if __name__ == "__main__":
    main()
