# UPGRADED v3 — reproducibility + ablation + significance
"""
preprocess.py  –  Step 1: Data Cleaning & Feature Engineering
─────────────────────────────────────────────────────────────
Loads all CIC-IDS2017 CSVs from data/raw/, cleans them, encodes labels,
scales features and saves artefacts to data/processed/.

Usage
-----
    python src/preprocess.py             # full dataset
    python src/preprocess.py --sample    # 20% sample (low-RAM machines)

Outputs
-------
    data/processed/clean_flows.csv
    data/processed/scaler.joblib
    data/processed/label_encoder.joblib
    data/processed/feature_names.joblib
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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
import torch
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
BASE_DIR   = Path(__file__).resolve().parent.parent
RAW_DIR    = BASE_DIR / "data" / "raw"
PROC_DIR   = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ── Feature columns (flow-level metadata – NO payload) ────────────────────────
FEATURE_COLS = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
    "Bwd IAT Max", "Bwd IAT Min",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Packet Length Min", "Packet Length Max",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "Average Packet Size", "Avg Fwd Segment Size",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# Auxiliary cols kept in CSV for graph_builder; excluded from node features
GRAPH_AUX_COLS = ["Source Port", "Destination Port", "Protocol"]

# Identifier columns – always dropped
ID_COLS = [
    "Flow ID", "Source IP", "Destination IP", "Timestamp",
    " Flow ID", " Source IP", " Destination IP", " Timestamp",
]

# ── Label mapping (covers all sub-labels in CIC-IDS2017) ─────────────────────
LABEL_MAP = {
    "BENIGN": 0,
    # DoS / DDoS family
    "DoS Hulk": 1, "DoS GoldenEye": 1, "DoS slowloris": 1,
    "DoS Slowhttptest": 1, "Heartbleed": 1, "DDoS": 1,
    # Brute-force (network behaviour similar to WebAttack)
    "FTP-Patator": 4, "SSH-Patator": 4,
    # PortScan
    "PortScan": 2,
    # Bot
    "Bot": 3,
    # Web attacks (multiple encoding variants found in dataset)
    "Web Attack \x96 Brute Force": 4, "Web Attack \x96 XSS": 4,
    "Web Attack \x96 Sql Injection": 4,
    "Web Attack \u2013 Brute Force": 4, "Web Attack \u2013 XSS": 4,
    "Web Attack \u2013 Sql Injection": 4,
    "Web Attack  Brute Force": 4, "Web Attack  XSS": 4,
    "Web Attack  Sql Injection": 4,
    # Infiltration
    "Infiltration": 5,
}

CLASS_NAMES = {
    0: "BENIGN", 1: "DoS/DDoS", 2: "PortScan",
    3: "Bot", 4: "WebAttack/BruteForce", 5: "Infiltration",
}


# ── Pipeline functions ─────────────────────────────────────────────────────────

def load_csvs(raw_dir: Path, sample_frac: float = 1.0) -> pd.DataFrame:
    """Load and concatenate every CSV in *raw_dir*.

    Parameters
    ----------
    raw_dir : Path
        Directory containing CIC-IDS2017 CSV files.
    sample_frac : float
        Fraction of rows to keep per file (default 1.0 = all rows).

    Returns
    -------
    pd.DataFrame  Concatenated raw dataframe.
    """
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        logger.error("No CSV files found in %s. Add CIC-IDS2017 CSVs there.", raw_dir)
        sys.exit(1)

    frames = []
    for f in csv_files:
        logger.info("  Loading %s …", f.name)
        try:
            df = pd.read_csv(f, low_memory=False)
            if sample_frac < 1.0:
                df = df.sample(frac=sample_frac, random_state=42)
            frames.append(df)
        except Exception as exc:
            logger.warning("  Skipping %s – error: %s", f.name, exc)

    if not frames:
        logger.error("All CSVs failed to load.")
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d rows from %d files.", len(combined), len(frames))
    return combined


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and the Label column values."""
    df.columns = df.columns.str.strip()
    if "Label" in df.columns:
        df["Label"] = df["Label"].astype(str).str.strip()
    return df


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifier columns that are not valid model features."""
    to_drop = [c for c in ID_COLS if c in df.columns]
    df = df.drop(columns=to_drop, errors="ignore")
    logger.info("Dropped id columns: %s", to_drop)
    return df


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw label strings to integer class IDs; drop unmapped rows."""
    if "Label" not in df.columns:
        logger.error("'Label' column not found. Check dataset format.")
        sys.exit(1)

    before = len(df)
    df["label"] = df["Label"].map(LABEL_MAP)

    unmapped = df[df["label"].isna()]["Label"].unique()
    if len(unmapped):
        logger.warning("Unmapped labels (dropped): %s", unmapped.tolist())

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    dist = df["label"].value_counts().rename(CLASS_NAMES).sort_index()
    logger.info(
        "Labels encoded: %d → %d rows\nClass distribution:\n%s",
        before, len(df), dist.to_string(),
    )
    return df


def select_features(df: pd.DataFrame) -> tuple:
    """Keep only allowed feature cols + aux cols + label.

    Returns
    -------
    df : pd.DataFrame
    feature_cols : list[str]  Feature columns found in the data.
    """
    avail_feats = [c for c in FEATURE_COLS if c in df.columns]
    avail_aux   = [c for c in GRAPH_AUX_COLS if c in df.columns]
    missing     = set(FEATURE_COLS) - set(avail_feats)
    if missing:
        logger.warning("Missing columns (skipped): %s", missing)

    keep = avail_feats + avail_aux + ["label"]
    df   = df[[c for c in keep if c in df.columns]].copy()
    logger.info("Kept %d feature cols + %d aux cols.", len(avail_feats), len(avail_aux))
    return df, avail_feats


def handle_missing(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Replace ±inf with NaN; fill NaN with per-column median."""
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    nan_counts = df[feature_cols].isna().sum()
    bad = nan_counts[nan_counts > 0]
    if len(bad):
        logger.info("NaN counts (before fill):\n%s", bad.to_string())
    medians = df[feature_cols].median()
    df[feature_cols] = df[feature_cols].fillna(medians)
    before = len(df)
    df = df.dropna(subset=feature_cols, how="all")
    logger.info("Dropped %d all-NaN rows.", before - len(df))
    return df


def scale_features(df: pd.DataFrame, feature_cols: list) -> tuple:
    """Fit-transform StandardScaler on feature columns.

    Returns
    -------
    df : pd.DataFrame  Scaled dataframe.
    scaler : StandardScaler
    """
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols].values)
    logger.info("StandardScaler applied to %d features.", len(feature_cols))
    return df, scaler


# ── Entry point ────────────────────────────────────────────────────────────────

def preprocess(sample: bool = False) -> None:
    """Full preprocessing pipeline.

    Parameters
    ----------
    sample : bool
        If True, load only 20 % of each CSV (use on machines with <16 GB RAM).
    """
    frac = 0.20 if sample else 1.0
    logger.info("=== Preprocessing (sample_frac=%.0f%%) ===", frac * 100)

    df = load_csvs(RAW_DIR, frac)
    df = normalise_columns(df)
    df = drop_id_columns(df)
    df = encode_labels(df)
    df, feature_cols = select_features(df)
    df = handle_missing(df, feature_cols)
    df, scaler = scale_features(df, feature_cols)
    df = df.reset_index(drop=True)

    # ── Save artefacts ────────────────────────────────────────────────────────
    csv_out = PROC_DIR / "clean_flows.csv"
    df.to_csv(csv_out, index=False)
    logger.info("Saved  %s  (%d rows × %d cols)", csv_out, *df.shape)

    joblib.dump(scaler, PROC_DIR / "scaler.joblib")
    joblib.dump(
        {"label_map": LABEL_MAP, "class_names": CLASS_NAMES},
        PROC_DIR / "label_encoder.joblib",
    )
    joblib.dump(feature_cols, PROC_DIR / "feature_names.joblib")

    logger.info("✅  Preprocessing complete.  Artefacts in %s", PROC_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess CIC-IDS2017 for GNN traffic classification."
    )
    parser.add_argument(
        "--sample", action="store_true",
        help="Use only 20%% of each CSV (for machines with <16 GB RAM).",
    )
    preprocess(sample=parser.parse_args().sample)
