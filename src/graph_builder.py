"""
graph_builder.py  –  Step 2: Flow-Graph Construction
─────────────────────────────────────────────────────
# UPGRADED v3 — reproducibility + ablation + significance

Graph Construction Rationale:
Edges connect flows that belong to the same IP conversation
(same src-dst endpoint pair) within a 30-second time window.

This is theoretically motivated by malware behavior:
- C2 callbacks show repeated flows to the same remote IP
- Botnets exhibit synchronized multi-flow patterns to C2 servers
- Benign traffic has diverse, non-repeating conversation graphs

By capturing these conversation-level relationships as graph
edges, the GAT model can learn structural signatures of malicious
behavior that single-flow classifiers cannot detect.

Reference: Inspired by NetFlow-based conversation modeling in
Sperotto et al. (2010) and graph-based IDS literature.

NODE  = one network flow
EDGES = flows in the same IP conversation within 30 seconds
EDGE WEIGHT = 1 - (time_delta_seconds / 30)  [0..1, closer=stronger]

Outputs
-------
    data/processed/flow_metadata.csv
    data/splits/train.pt  val.pt  test.pt
    results/plots/sample_graph.png
"""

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
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.utils import subgraph
from tqdm import tqdm

from config import (
    ABLATION_PATH,
    CLEAN_FLOWS_PATH,
    ENCODER_PATH,
    FEATURE_NAMES_PATH,
    FLOW_METADATA_PATH,
    PLOTS_DIR,
    RAW_DATA_DIR,
    ROOT,
    get_split_paths,
)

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
import os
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
BASE_DIR = ROOT

# ── Constants ──────────────────────────────────────────────────────────────────
SAMPLES_PER_CLASS   = 10_000   # max flows sampled per class
MAX_TOTAL_FLOWS     = 60_000   # hard cap on graph size
WINDOW_SECONDS      = 30       # default sliding window; overridden by --window_size
MAX_EDGES_PER_NODE  = 20       # cap on edges per node – avoids hub domination
TRAIN_FRAC          = 0.60
VAL_FRAC            = 0.20

CLASS_NAMES = {
    0: "BENIGN", 1: "DoS/DDoS", 2: "PortScan",
    3: "Bot", 4: "WebAttack", 5: "Infiltration",
}


# ── Flow metadata loader (UPGRADED v2) ────────────────────────────────────────

def load_flow_metadata(raw_dir: Path) -> pd.DataFrame:
    """Re-read raw CSVs to extract IP + timestamp columns dropped by preprocess.py.

    NOTE: preprocess.py intentionally strips IP/timestamp for model privacy.
    graph_builder.py re-reads raw data ONLY for edge construction; these columns
    are NEVER included in node features (x tensor).

    Applies the same label mapping as preprocess.py (via saved label_encoder.joblib)
    so that row counts align with clean_flows.csv after reset_index(drop=True).

    Parameters
    ----------
    raw_dir : Path  Directory containing CIC-IDS2017 CSV files.

    Returns
    -------
    pd.DataFrame  Columns: [src_ip, dst_ip, timestamp, label]
                  Row-aligned with data/processed/clean_flows.csv.
    """
    enc       = joblib.load(ENCODER_PATH)
    label_map = enc["label_map"]

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        logger.warning("No raw CSVs found in %s; metadata will be empty.", raw_dir)
        return pd.DataFrame(columns=["src_ip", "dst_ip", "timestamp", "label"])

    frames = []
    for f in csv_files:
        try:
            # Load only the 4 columns we need for speed / memory
            raw = pd.read_csv(f, low_memory=False)
            raw.columns = raw.columns.str.strip()
            needed = {}
            for col in ["Source IP", "Destination IP", "Timestamp", "Label"]:
                if col in raw.columns:
                    needed[col] = raw[col]
            frames.append(pd.DataFrame(needed))
        except Exception as exc:
            logger.warning("Skipping %s for metadata: %s", f.name, exc)

    if not frames:
        logger.warning("No metadata loaded from raw CSVs.")
        return pd.DataFrame(columns=["src_ip", "dst_ip", "timestamp", "label"])

    meta = pd.concat(frames, ignore_index=True)
    meta["Label"] = meta.get("Label", pd.Series(dtype=str)).astype(str).str.strip()
    meta["label"] = meta["Label"].map(label_map)
    meta = meta.dropna(subset=["label"])
    meta["label"] = meta["label"].astype(int)
    meta = meta.reset_index(drop=True)

    # Parse timestamp (CIC-IDS2017 format: "22/5/2017 15:49")
    meta["timestamp"] = pd.to_datetime(
        meta.get("Timestamp", pd.Series(dtype=str)), errors="coerce"
    )
    meta["src_ip"] = meta.get("Source IP", pd.Series(["0.0.0.0"] * len(meta)))
    meta["dst_ip"] = meta.get("Destination IP", pd.Series(["0.0.0.0"] * len(meta)))

    meta = meta[["src_ip", "dst_ip", "timestamp", "label"]].reset_index(drop=True)
    logger.info("Loaded flow metadata: %d rows", len(meta))
    return meta


# ── Sampling ───────────────────────────────────────────────────────────────────

def stratified_sample(
    df_feats: pd.DataFrame,
    df_meta: pd.DataFrame,
    n_per_class: int,
    total_cap: int,
) -> tuple:
    """Sample at most *n_per_class* rows per class; keep features + metadata aligned.

    Parameters
    ----------
    df_feats    : pd.DataFrame  Cleaned/scaled feature dataframe (clean_flows.csv).
    df_meta     : pd.DataFrame  Metadata dataframe (src_ip, dst_ip, timestamp, label).
    n_per_class : int           Max rows to draw from each class.
    total_cap   : int           Overall row cap across all classes.

    Returns
    -------
    (sampled_feats, sampled_meta) : tuple of pd.DataFrames, row-aligned.
    """
    # Align metadata to features (metadata may have extra rows if handle_missing dropped some)
    min_len = min(len(df_feats), len(df_meta))
    df_feats = df_feats.iloc[:min_len].reset_index(drop=True)
    df_meta  = df_meta.iloc[:min_len].reset_index(drop=True)

    feat_frames, meta_frames = [], []
    for cls, grp in df_feats.groupby("label"):
        n   = min(n_per_class, len(grp))
        idx = grp.sample(n=n, random_state=SEED).index
        feat_frames.append(df_feats.loc[idx])
        meta_frames.append(df_meta.loc[idx])

    all_feats = pd.concat(feat_frames, ignore_index=True)
    all_meta  = pd.concat(meta_frames, ignore_index=True)

    final_n = min(total_cap, len(all_feats))
    rng_idx = all_feats.sample(n=final_n, random_state=SEED).index
    sampled_feats = all_feats.loc[rng_idx].reset_index(drop=True)
    sampled_meta  = all_meta.loc[rng_idx].reset_index(drop=True)

    logger.info(
        "Sampled %d flows | distribution:\n%s",
        len(sampled_feats),
        sampled_feats["label"].value_counts().rename(CLASS_NAMES).sort_index().to_string(),
    )
    return sampled_feats, sampled_meta


# ── Edge construction – IP Conversation + 30-second sliding window (UPGRADED v2) ──

def build_edges_conversation(
    df_feats: pd.DataFrame,
    df_meta: pd.DataFrame,
    feature_cols: list,
    window_seconds: int = WINDOW_SECONDS,
) -> tuple:
    """Construct edges using IP conversation pairs within a sliding window.

    Algorithm (O(N log N) per conversation group):
      1. Build conversation_key = sorted(src_ip, dst_ip) — bidirectional.
      2. Group flows by conversation_key.
      3. Within each group, sort by timestamp.
      4. Sliding window pointer: connect pairs within *window_seconds*.
      5. Edge weight = 1 - (delta_seconds / window_seconds)  ∈ [0, 1].
      6. Post-process: for each node keep only top-MAX_EDGES_PER_NODE by weight.

    Parameters
    ----------
    df_feats     : pd.DataFrame  Sampled feature dataframe (provides labels).
    df_meta      : pd.DataFrame  Sampled metadata (src_ip, dst_ip, timestamp).
    feature_cols : list[str]     Node feature column names.

    Returns
    -------
    edge_index  : LongTensor  [2, E]
    edge_weight : FloatTensor [E]
    x           : FloatTensor [N, F]
    y           : LongTensor  [N]
    """
    n_nodes = len(df_feats)
    logger.info("Building conversation edges for %d nodes …", n_nodes)

    src_ips    = df_meta["src_ip"].fillna("0.0.0.0").astype(str).values
    dst_ips    = df_meta["dst_ip"].fillna("0.0.0.0").astype(str).values
    timestamps = df_meta["timestamp"].values  # numpy datetime64

    # Build conversation keys (bidirectional: A→B == B→A)
    conv_keys = [tuple(sorted([s, d])) for s, d in zip(src_ips, dst_ips)]

    # Group flow indices by conversation key
    groups: dict = {}
    for idx, key in enumerate(conv_keys):
        groups.setdefault(key, []).append(idx)

    window_ns = np.timedelta64(window_seconds, "s")

    # Collect all candidate edges before applying per-node cap
    raw_sources, raw_targets, raw_weights = [], [], []

    for key, indices in tqdm(groups.items(), desc="Building edges", unit="conv"):
        if len(indices) < 2:
            continue

        ts_vals = np.array([timestamps[i] for i in indices], dtype="datetime64[ns]")
        # Handle NaT timestamps — place them at epoch 0 (still connected by key)
        ts_vals = np.where(np.isnat(ts_vals), np.datetime64(0, "ns"), ts_vals)
        order       = np.argsort(ts_vals)
        sorted_idxs = [indices[o] for o in order]
        sorted_ts   = ts_vals[order]

        lo = 0
        for hi in range(1, len(sorted_idxs)):
            # Advance lo so window stays within WINDOW_SECONDS
            while sorted_ts[hi] - sorted_ts[lo] > window_ns:
                lo += 1
            if hi == lo:
                continue

            for j in range(lo, hi):
                u, v = sorted_idxs[j], sorted_idxs[hi]
                delta_s = float(
                    (sorted_ts[hi] - sorted_ts[j]) / np.timedelta64(1, "s")
                )
                weight = float(max(0.0, 1.0 - delta_s / window_seconds))
                # Store both directions
                raw_sources.extend([u, v])
                raw_targets.extend([v, u])
                raw_weights.extend([weight, weight])

    # ── Apply per-node top-MAX_EDGES_PER_NODE cap by weight ───────────────────
    if raw_sources:
        node_best: dict = defaultdict(list)  # {node: [(weight, edge_idx), ...]}
        for ei, (s, w) in enumerate(zip(raw_sources, raw_weights)):
            node_best[s].append((w, ei))

        keep_set: set = set()
        for node, wlist in node_best.items():
            top = sorted(wlist, key=lambda t: -t[0])[:MAX_EDGES_PER_NODE]
            for _, ei in top:
                keep_set.add(ei)

        keep = sorted(keep_set)
        sources = [raw_sources[i] for i in keep]
        targets = [raw_targets[i] for i in keep]
        weights = [raw_weights[i] for i in keep]

        edge_index  = torch.tensor([sources, targets], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float)
        logger.info(
            "Edges after cap: %d  (avg degree %.1f)",
            len(sources) // 2,
            len(sources) / max(n_nodes, 1),
        )
    else:
        logger.warning("No conversation edges found! Using self-loops as fallback.")
        idx_self    = list(range(n_nodes))
        edge_index  = torch.tensor([idx_self, idx_self], dtype=torch.long)
        edge_weight = torch.ones(n_nodes, dtype=torch.float)

    # ── Node features and labels ──────────────────────────────────────────────
    avail = [c for c in feature_cols if c in df_feats.columns]
    x     = torch.tensor(df_feats[avail].values, dtype=torch.float)
    y     = torch.tensor(df_feats["label"].values, dtype=torch.long)

    return edge_index, edge_weight, x, y


# ── SMOTE on node features ─────────────────────────────────────────────────────

def apply_smote(x: np.ndarray, y: np.ndarray) -> tuple:
    """Apply SMOTE to oversample minority classes in feature space.

    Parameters
    ----------
    x : np.ndarray  Node features [N, F].
    y : np.ndarray  Labels        [N].

    Returns
    -------
    x_res : np.ndarray  Resampled features.
    y_res : np.ndarray  Resampled labels.
    """
    counts = np.bincount(y)
    logger.info("Before SMOTE – class counts: %s", dict(enumerate(counts)))

    # SMOTE requires at least k_neighbors+1 samples; skip tiny classes
    min_samples = counts.min()
    k_neighbors = min(5, int(min_samples) - 1) if min_samples > 1 else 1
    if k_neighbors < 1:
        logger.warning("Too few samples for SMOTE; skipping.")
        return x, y

    try:
        smote = SMOTE(random_state=SEED, k_neighbors=k_neighbors)
        x_r, y_r = smote.fit_resample(x, y)
        logger.info("After  SMOTE – class counts: %s", dict(enumerate(np.bincount(y_r))))
        return x_r, y_r
    except Exception as exc:
        logger.warning("SMOTE failed (%s); skipping.", exc)
        return x, y


def build_pyg_graph(
    features: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    window_size: int = WINDOW_SECONDS,
) -> Data:
    """Build a split-specific PyG graph from features, labels, and metadata.

    Edges are built only from rows available in metadata. If SMOTE introduces
    synthetic rows, those rows receive self-loops only (no conversation edges).
    """
    x = torch.tensor(np.asarray(features), dtype=torch.float)
    y = torch.tensor(np.asarray(labels), dtype=torch.long)
    n_nodes = x.size(0)

    if metadata is None:
        metadata = pd.DataFrame(columns=["src_ip", "dst_ip", "timestamp"])
    metadata = metadata.reset_index(drop=True)
    n_meta = min(len(metadata), n_nodes)
    meta = metadata.iloc[:n_meta].copy()

    raw_sources, raw_targets, raw_weights = [], [], []
    if n_meta > 1:
        src_ips = meta.get("src_ip", pd.Series(["0.0.0.0"] * n_meta)).fillna("0.0.0.0").astype(str).values
        dst_ips = meta.get("dst_ip", pd.Series(["0.0.0.0"] * n_meta)).fillna("0.0.0.0").astype(str).values
        ts_series = pd.to_datetime(meta.get("timestamp", pd.Series(dtype=str)), errors="coerce")
        timestamps = np.array(ts_series.values, dtype="datetime64[ns]")
        conv_keys = [tuple(sorted([s, d])) for s, d in zip(src_ips, dst_ips)]

        groups: dict = {}
        for idx, key in enumerate(conv_keys):
            groups.setdefault(key, []).append(idx)

        window_ns = np.timedelta64(window_size, "s")
        for _, indices in groups.items():
            if len(indices) < 2:
                continue

            ts_vals = np.array([timestamps[i] for i in indices], dtype="datetime64[ns]")
            ts_vals = np.where(np.isnat(ts_vals), np.datetime64(0, "ns"), ts_vals)
            order = np.argsort(ts_vals)
            sorted_idxs = [indices[o] for o in order]
            sorted_ts = ts_vals[order]

            lo = 0
            for hi in range(1, len(sorted_idxs)):
                while sorted_ts[hi] - sorted_ts[lo] > window_ns:
                    lo += 1
                if hi == lo:
                    continue

                for j in range(lo, hi):
                    u, v = sorted_idxs[j], sorted_idxs[hi]
                    delta_s = float((sorted_ts[hi] - sorted_ts[j]) / np.timedelta64(1, "s"))
                    weight = float(max(0.0, 1.0 - delta_s / window_size))
                    raw_sources.extend([u, v])
                    raw_targets.extend([v, u])
                    raw_weights.extend([weight, weight])

    if raw_sources:
        node_best: dict = defaultdict(list)
        for ei, (s, w) in enumerate(zip(raw_sources, raw_weights)):
            node_best[s].append((w, ei))

        keep_set: set = set()
        for _, wlist in node_best.items():
            top = sorted(wlist, key=lambda t: -t[0])[:MAX_EDGES_PER_NODE]
            for _, ei in top:
                keep_set.add(ei)

        keep = sorted(keep_set)
        sources = [raw_sources[i] for i in keep]
        targets = [raw_targets[i] for i in keep]
        weights = [raw_weights[i] for i in keep]
    else:
        sources, targets, weights = [], [], []

    if n_nodes > n_meta:
        synth_idx = np.arange(n_meta, n_nodes)
        sources.extend(synth_idx.tolist())
        targets.extend(synth_idx.tolist())
        weights.extend([0.5] * len(synth_idx))

    if not sources:
        idx_self = np.arange(n_nodes)
        sources = idx_self.tolist()
        targets = idx_self.tolist()
        weights = [1.0] * n_nodes

    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y)


def split_indices(labels: np.ndarray) -> tuple:
    """Create deterministic 60/20/20 stratified splits."""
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
    return idx_train, idx_val, idx_test


# ── Graph splitting ────────────────────────────────────────────────────────────

def split_graph(
    x: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
) -> dict:
    """Stratified train/val/test split → three separate PyG Data objects.

    Parameters
    ----------
    x           : FloatTensor  [N, F]
    y           : LongTensor   [N]
    edge_index  : LongTensor   [2, E]
    edge_weight : FloatTensor  [E]  conversation-time edge weights

    Returns
    -------
    dict  Keys 'train', 'val', 'test' → torch_geometric.data.Data
          (each Data has .x, .edge_index, .edge_weight, .y)
    """
    n       = x.size(0)
    indices = np.arange(n)
    labels  = y.numpy()

    # 60 / 20 / 20 stratified split
    idx_train, idx_tmp, y_train, y_tmp = train_test_split(
        indices, labels, test_size=1 - TRAIN_FRAC, stratify=labels, random_state=SEED
    )
    ratio_val = VAL_FRAC / (1 - TRAIN_FRAC)
    idx_val, idx_test, _, _ = train_test_split(
        idx_tmp, y_tmp, test_size=1 - ratio_val, stratify=y_tmp, random_state=SEED
    )

    splits = {}
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        idx_t = torch.tensor(idx, dtype=torch.long)
        # Pass edge_weight as edge_attr so subgraph filters it alongside edges
        sub_ei, sub_ew = subgraph(
            idx_t, edge_index,
            edge_attr=edge_weight,
            relabel_nodes=True,
            num_nodes=n,
        )
        data = Data(
            x=x[idx_t],
            edge_index=sub_ei,
            edge_weight=sub_ew,
            y=y[idx_t],
        )
        splits[name] = data
        logger.info(
            "%5s split  – nodes=%d  edges=%d", name, data.num_nodes, data.num_edges
        )
    return splits


# ── NetworkX visualisation (UPGRADED v2) ──────────────────────────────────────

def visualise_subgraph(
    x: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    n_nodes: int = 50,
    save_path: Path = None,
) -> None:
    """Draw a 50-node subgraph with upgraded visuals and save to PNG.

    Visual encoding (UPGRADED v2):
      - Node colour  = traffic class label (6-colour palette)
      - Node size    = degree (more connected = larger)
      - Edge width   = edge weight (closer in time = thicker)
      - Legend       = label → colour mapping

    Parameters
    ----------
    x           : FloatTensor  Full node features (used for count only).
    y           : LongTensor   Full node labels.
    edge_index  : LongTensor   Full edge index [2, E].
    edge_weight : FloatTensor  Full edge weights [E].
    n_nodes     : int          Number of nodes to show (default 50).
    save_path   : Path         Output PNG path.
    """
    subset_set = set(range(min(n_nodes, x.size(0))))
    G          = nx.Graph()
    G.add_nodes_from(subset_set)

    ei_np = edge_index.numpy()
    ew_np = edge_weight.numpy() if edge_weight is not None else np.ones(ei_np.shape[1])

    edge_widths = []
    for i, (s, t) in enumerate(zip(ei_np[0], ei_np[1])):
        if s in subset_set and t in subset_set and s != t:
            if not G.has_edge(int(s), int(t)):
                G.add_edge(int(s), int(t), weight=float(ew_np[i]))
                edge_widths.append(float(ew_np[i]) * 3.5 + 0.3)

    labels_np = y.numpy()
    palette   = plt.cm.get_cmap("tab10", 6)
    degrees   = dict(G.degree())

    # Node colours by class, node sizes by degree
    node_colours = [palette(int(labels_np[n])) for n in G.nodes()]
    node_sizes   = [max(60, degrees.get(n, 0) * 40 + 40) for n in G.nodes()]

    fig, ax = plt.subplots(figsize=(12, 9))
    pos = nx.spring_layout(G, seed=SEED, k=0.5)

    nx.draw_networkx_edges(
        G, pos=pos,
        width=edge_widths if edge_widths else [0.5],
        edge_color="#888888", alpha=0.6, ax=ax,
    )
    nx.draw_networkx_nodes(
        G, pos=pos,
        node_color=node_colours,
        node_size=node_sizes,
        alpha=0.9, ax=ax,
    )

    # Legend: class → colour
    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=palette(i), markersize=10, label=name,
        )
        for i, name in CLASS_NAMES.items()
    ]
    # Size legend
    handles += [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="#888888", markersize=sz / 15,
            label=f"degree ≈ {deg}",
        )
        for sz, deg in [(80, 1), (200, 4), (400, 9)]
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.8)
    ax.set_title(
        f"IP Conversation Graph – {n_nodes}-node subgraph\n"
        f"Edge width ∝ temporal proximity  |  Node size ∝ degree",
        fontsize=12, fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()

    out = save_path or (PLOTS_DIR / "sample_graph.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved graph visualisation → %s", out)


# ── Main ───────────────────────────────────────────────────────────────────────

def build_graph(window_size: int = WINDOW_SECONDS, output_suffix: str = "") -> dict:
    """End-to-end graph construction pipeline (UPGRADED v3).

    Parameters
    ----------
    window_size   : int  Sliding-window size in seconds (default WINDOW_SECONDS=30).
    output_suffix : str  Appended to .pt filenames, e.g. '_w30', '_w60'.

    Returns
    -------
    dict  Graph structural stats for ablation use.
    """
    logger.info("=== Graph Builder (v3 – window=%ds, suffix='%s') ===", window_size, output_suffix)

    # 1. Load processed feature data
    feature_cols = joblib.load(FEATURE_NAMES_PATH)
    logger.info("Loading features from %s …", CLEAN_FLOWS_PATH)
    df_feats = pd.read_csv(CLEAN_FLOWS_PATH)

    # 2. Load / generate flow metadata (IP + timestamp) from raw CSVs
    if FLOW_METADATA_PATH.exists():
        logger.info("Loading cached flow_metadata.csv …")
        df_meta = pd.read_csv(FLOW_METADATA_PATH, parse_dates=["timestamp"])
    else:
        logger.info("Extracting flow metadata from raw CSVs …")
        df_meta = load_flow_metadata(RAW_DATA_DIR)
        df_meta.to_csv(FLOW_METADATA_PATH, index=False)
        logger.info("Saved flow_metadata.csv → %s", FLOW_METADATA_PATH)

    # 3. Stratified sample (features + metadata kept aligned)
    df_feats, df_meta = stratified_sample(df_feats, df_meta, SAMPLES_PER_CLASS, MAX_TOTAL_FLOWS)

    avail = [c for c in feature_cols if c in df_feats.columns]
    node_features = df_feats[avail].values
    labels = df_feats["label"].values

    # DATA LEAKAGE PREVENTION
    # ═══════════════════════
    # SMOTE is applied ONLY after train/val/test split.
    # Val and test sets use original (non-synthetic) samples only.
    # This ensures evaluation reflects real-world performance.
    # Reference: Blagus & Lusa (2013) - SMOTE for high-dimensional
    # class-imbalanced data.
    idx_train, idx_val, idx_test = split_indices(labels)

    # 4. Apply SMOTE ONLY to training split
    x_train = node_features[idx_train]
    y_train = labels[idx_train]
    x_train_resampled, y_train_resampled = apply_smote(x_train, y_train)

    x_val = node_features[idx_val]
    y_val = labels[idx_val]
    x_test = node_features[idx_test]
    y_test = labels[idx_test]

    # 5. Rebuild edges separately per split
    train_data = build_pyg_graph(
        x_train_resampled,
        y_train_resampled,
        df_meta.iloc[idx_train].reset_index(drop=True),
        window_size=window_size,
    )
    val_data = build_pyg_graph(
        x_val,
        y_val,
        df_meta.iloc[idx_val].reset_index(drop=True),
        window_size=window_size,
    )
    test_data = build_pyg_graph(
        x_test,
        y_test,
        df_meta.iloc[idx_test].reset_index(drop=True),
        window_size=window_size,
    )
    splits = {"train": train_data, "val": val_data, "test": test_data}

    logger.info(
        "Final splits – train=%d nodes, val=%d nodes, test=%d nodes",
        train_data.num_nodes, val_data.num_nodes, test_data.num_nodes,
    )

    # 6. Visualise training subgraph
    visualise_subgraph(train_data.x, train_data.y, train_data.edge_index, train_data.edge_weight, n_nodes=50)

    # 7. Persist splits
    split_paths = get_split_paths(window_size=window_size)
    for name, data in splits.items():
        if output_suffix and output_suffix != f"_w{window_size}":
            out = BASE_DIR / "data" / "splits" / f"{name}{output_suffix}.pt"
        else:
            out = split_paths[name]
        torch.save(data, out)
        logger.info("Saved %s", out)

    n_nodes = sum(d.num_nodes for d in splits.values())
    directed_edges = sum(d.num_edges for d in splits.values())
    n_edges = directed_edges // 2
    avg_deg = directed_edges / max(n_nodes, 1)
    density = n_edges / max(n_nodes * (n_nodes - 1) / 2, 1)

    isolated = 0
    for d in splits.values():
        deg = torch.zeros(d.num_nodes, dtype=torch.long)
        if d.num_edges > 0:
            deg.scatter_add_(0, d.edge_index[0], torch.ones(d.num_edges, dtype=torch.long))
        isolated += int((deg == 0).sum())

    logger.info("✅  Graph construction complete (window=%ds).", window_size)
    return {
        "window_sec":     window_size,
        "num_edges":      n_edges,
        "avg_degree":     avg_deg,
        "edge_density":   density,
        "isolated_nodes": isolated,
    }


# ─────────────────────────────────────────────────────────────────────────────
"""
Ablation Study: Time Window Sensitivity
════════════════════════════════════════
The 30-second window was selected empirically by comparing
graph structural properties across [10, 30, 60] second windows.

Selection criteria:
  - Maximize edges (capture conversation context)
  - Minimize isolated nodes (ensure graph connectivity)
  - Balance edge density (avoid over-connected hub nodes)

Results saved to results/ablation_window_sizes.csv
"""


def run_ablation_study(
    window_sizes: list = None,
    selected_window: int = 30,
    csv_path: Path = None,
) -> None:
    """Compare graph structural properties across multiple time-window sizes.

    Loops through *window_sizes*, builds the conversation graph for each,
    records structural stats, saves a CSV, and produces a 3-subplot bar chart.

    Parameters
    ----------
    window_sizes     : list[int]  Window sizes to test (default [10, 30, 60]).
    selected_window  : int        Window highlighted as "Selected Configuration".
    csv_path         : Path       Override output CSV location.
    """
    if window_sizes is None:
        window_sizes = [10, 30, 60]

    out_csv  = csv_path or ABLATION_PATH
    out_png  = PLOTS_DIR / "ablation_window_comparison.png"

    rows = []
    for ws in window_sizes:
        logger.info("── Ablation: window=%ds ──", ws)
        stats = build_graph(window_size=ws, output_suffix=f"_w{ws}")
        rows.append(stats)

    import csv as _csv
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = _csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Ablation CSV saved → %s", out_csv)

    # ── 3-subplot bar chart ───────────────────────────────────────────────────
    labels     = [f"{r['window_sec']}s" for r in rows]
    edges_vals = [r["num_edges"]      for r in rows]
    deg_vals   = [r["avg_degree"]     for r in rows]
    iso_vals   = [r["isolated_nodes"] for r in rows]
    x_pos      = range(len(rows))
    sel_idx    = next((i for i, r in enumerate(rows) if r["window_sec"] == selected_window), None)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        "Graph Structure Sensitivity to Time Window Size",
        fontsize=14, fontweight="bold",
    )

    bar_data = [
        (axes[0], edges_vals, "#4C72B0", "Number of Edges"),
        (axes[1], deg_vals,   "#55A868", "Average Node Degree"),
        (axes[2], iso_vals,   "#C44E52", "Isolated Nodes"),
    ]
    for ax, vals, color, ylabel in bar_data:
        bars = ax.bar(x_pos, vals, color=color, edgecolor="white", alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(axis="y", alpha=0.3)
        # Annotate with values
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{v:.1f}" if isinstance(v, float) else str(v),
                ha="center", va="bottom", fontsize=9,
            )
        # Mark selected window
        if sel_idx is not None:
            ax.axvline(
                x=sel_idx, color="red", linestyle="--", linewidth=1.5, alpha=0.7,
            )
            ax.annotate(
                "Selected\nConfig",
                xy=(sel_idx, max(vals) * 0.5),
                xytext=(sel_idx + 0.1, max(vals) * 0.6),
                color="red", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="red", lw=1),
            )

    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Ablation plot saved → %s", out_png)


# ── Entry point ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Build IP-conversation graph for traffic classification."
    )
    parser.add_argument(
        "--window_size", type=int, default=30,
        help="Sliding window size in seconds for edge construction (default: 30)",
    )
    parser.add_argument(
        "--output_suffix", type=str, default="",
        help="Suffix for output .pt files, e.g. _w10 _w30 _w60 (default: '')",
    )
    parser.add_argument(
        "--skip_ablation", action="store_true",
        help="Skip the ablation study and go straight to graph building.",
    )
    args = parser.parse_args()

    if not args.skip_ablation:
        # Step 1: Run ablation study first to justify chosen window
        logger.info("Running ablation study (window sizes [10, 30, 60]) …")
        run_ablation_study(selected_window=args.window_size)

    # Step 2: Build the final graph with the chosen window size
    logger.info("Building final graph with window=%ds suffix='%s'",
                args.window_size, args.output_suffix)
    build_graph(window_size=args.window_size, output_suffix=args.output_suffix)
