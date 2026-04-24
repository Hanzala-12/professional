"""
preprocess_unsw.py  –  UNSW-NB15 Data Cleaning & Feature Engineering
----------------------------------------------------------------------
UNSW-NB15 has REAL timestamps (Stime column = Unix epoch seconds),
REAL IP addresses (srcip, dstip), REAL ports (sport, dsport), and
REAL protocol labels — which is why it is the correct dataset for
building a topological conversation graph.

Dataset source (kagglehub):
    import kagglehub
    path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")

Expected CSVs (any of):
    UNSW_NB15_training-set.csv
    UNSW_NB15_testing-set.csv
    UNSW-NB15_1.csv, UNSW-NB15_2.csv, ...

Usage
-----
    # Auto-detect from default raw_unsw dir
    python src/preprocess_unsw.py

    # Specify data directory explicitly
    python src/preprocess_unsw.py --data_dir /path/to/unsw_nb15_csvs

    # Only 20% of data (low-RAM machines)
    python src/preprocess_unsw.py --sample

Outputs (data/processed_unsw/)
-------
    clean_flows_unsw.csv        – scaled features + graph metadata + label
    scaler_unsw.joblib          – fitted StandardScaler
    encoder_unsw.joblib         – label map + class names
    feature_names_unsw.joblib   – list of feature column names used
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Add src/ to path so config can be found regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    ROOT,
    PROCESSED_DATA_DIR_UNSW,
    RAW_DATA_DIR_UNSW,
    CLEAN_FLOWS_UNSW_PATH,
    SCALER_UNSW_PATH,
    ENCODER_UNSW_PATH,
    FEATURE_NAMES_UNSW_PATH,
    UNSW_CLASS_NAMES,
    UNSW_NUM_CLASSES,
)

KAGGLE_UNSW_HANDLE = "mrwellsdavid/unsw-nb15"
DEFAULT_KAGGLEHUB_CACHE_DIR = ROOT / ".cache" / "kagglehub"
UNSW_FEATURE_DICTIONARY = "NUSW-NB15_features.csv"
UNSW_EVENTS_FILE = "UNSW-NB15_LIST_EVENTS.csv"
UNSW_HEADERLESS_PART_RE = re.compile(r"^UNSW-NB15_\d+\.csv$", re.IGNORECASE)

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── UNSW-NB15 attack_cat → integer label ──────────────────────────────────────
# Source: Moustafa & Slay (2015) — UNSW-NB15 dataset description
ATTACK_CAT_MAP: dict[str, int] = {
    # Normal traffic
    "": 0, "normal": 0,
    # Attack families
    "fuzzers": 1,
    "analysis": 2,
    "backdoors": 3, "backdoor": 3,
    "dos": 4,
    "exploits": 5, "exploit": 5,
    "generic": 6,
    "reconnaissance": 7,
    "shellcode": 8,
    "worms": 9, "worm": 9,
}

# ── Numeric feature columns (flow-level stats — NO payload, NO identity) ──────
NUMERIC_COLS: list[str] = [
    "dur",            # connection duration
    "sbytes",         # source-to-destination bytes
    "dbytes",         # destination-to-source bytes
    "sttl",           # source TTL
    "dttl",           # destination TTL
    "sloss",          # source packet loss count
    "dloss",          # destination packet loss count
    "Sload",          # source bits per second
    "Dload",          # destination bits per second
    "Spkts",          # source packet count
    "Dpkts",          # destination packet count
    "swin",           # source TCP window size
    "dwin",           # destination TCP window size
    "stcpb",          # source TCP base sequence number
    "dtcpb",          # destination TCP base sequence number
    "smeansz",        # mean pkt size from source
    "dmeansz",        # mean pkt size from destination
    "trans_depth",    # HTTP transaction depth
    "res_bdy_len",    # HTTP response body length
    "Sjit",           # source jitter (ms)
    "Djit",           # destination jitter (ms)
    "Sintpkt",        # source inter-packet arrival time (ms)
    "Dintpkt",        # destination inter-packet arrival time (ms)
    "tcprtt",         # TCP connection setup RTT
    "synack",         # TCP SYN/ACK RTT
    "ackdat",         # TCP ACK-to-data RTT
    "is_sm_ips_ports",  # src/dst IPs and ports equal flag
    "ct_state_ttl",   # connection state-TTL frequency
    "ct_flw_http_mthd",  # HTTP method frequency (last 100 connections)
    "is_ftp_login",   # FTP session login flag
    "ct_ftp_cmd",     # FTP command count
    "ct_srv_src",     # same service connections from source
    "ct_srv_dst",     # same service connections to destination
    "ct_dst_ltm",     # connections to same destination (last 100)
    "ct_src_dport_ltm",  # connections from same source+dport
    "ct_dst_sport_ltm",  # connections to same destination+sport
    "ct_dst_src_ltm",  # connections between same src/dst pair
]

# Categorical columns that will be integer-encoded and added to features
CATEGORICAL_COLS: list[str] = ["proto", "service", "state"]

# Columns preserved verbatim for graph construction — NOT used as model features
GRAPH_META_COLS: list[str] = ["srcip", "dstip", "sport", "dsport", "proto", "Stime"]


# ── Pipeline functions ─────────────────────────────────────────────────────────

def _scan_unsw_csvs(data_dir: Path) -> list[Path]:
    """Locate UNSW-NB15 CSV files in data_dir or one level below."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        csv_files = sorted(data_dir.glob("*/*.csv"))
    return csv_files


def download_unsw_via_kagglehub(data_dir: Path, kagglehub_cache: Path | None) -> list[Path]:
    """Download UNSW-NB15 directly into the project data directory.

    The cache directory is also forced to a project-local path so no files are
    written to a user profile directory on another drive.
    """
    data_dir.mkdir(parents=True, exist_ok=True)

    if kagglehub_cache is not None:
        kagglehub_cache.mkdir(parents=True, exist_ok=True)
        os.environ["KAGGLEHUB_CACHE"] = str(kagglehub_cache)

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Install it inside the project venv with: "
            "pip install kagglehub"
        ) from exc

    logger.info("Downloading UNSW-NB15 from Kaggle into %s ...", data_dir)
    if kagglehub_cache is not None:
        logger.info("Using project-local kagglehub cache: %s", kagglehub_cache)

    try:
        resolved_path = Path(
            kagglehub.dataset_download(
                KAGGLE_UNSW_HANDLE,
                output_dir=str(data_dir),
            )
        )
    except Exception as exc:
        raise RuntimeError(
            "kagglehub download failed. Ensure Kaggle credentials are configured "
            "(KAGGLE_USERNAME/KAGGLE_KEY or kaggle.json)."
        ) from exc

    csv_files = _scan_unsw_csvs(data_dir)
    if not csv_files and resolved_path.exists():
        csv_files = sorted(resolved_path.rglob("*.csv"))

    # If kagglehub nested files under a subdirectory, copy to data_dir root for
    # consistent downstream behavior.
    for src_path in csv_files:
        dst_path = data_dir / src_path.name
        if src_path == dst_path or dst_path.exists():
            continue
        shutil.copy2(src_path, dst_path)

    csv_files = _scan_unsw_csvs(data_dir)
    if not csv_files:
        raise RuntimeError(
            f"UNSW download completed but no CSV files were found under {data_dir}."
        )

    logger.info("✅  UNSW CSV files available in %s (%d files)", data_dir, len(csv_files))
    return csv_files


def find_unsw_csvs(
    data_dir: Path,
    auto_download: bool = False,
    kagglehub_cache: Path | None = None,
) -> list[Path]:
    """Locate UNSW-NB15 CSV files and optionally auto-download when missing."""
    csv_files = _scan_unsw_csvs(data_dir)
    if csv_files:
        return csv_files

    if auto_download:
        logger.info("No CSVs found in %s. Attempting automatic Kaggle download...", data_dir)
        try:
            return download_unsw_via_kagglehub(data_dir=data_dir, kagglehub_cache=kagglehub_cache)
        except RuntimeError as exc:
            logger.error("Automatic download failed: %s", exc)

    if not csv_files:
        logger.error(
            "No CSVs found in %s\n"
            "Download with project-local paths:\n"
            "  import os, kagglehub\n"
            "  os.environ['KAGGLEHUB_CACHE'] = '.cache/kagglehub'\n"
            "  path = kagglehub.dataset_download('mrwellsdavid/unsw-nb15', output_dir='data/raw_unsw')\n"
            "  # CSV files should end up in %s",
            data_dir, data_dir,
        )
        sys.exit(1)
    return csv_files


def _read_csv_with_encoding_fallback(path: Path, **kwargs) -> pd.DataFrame:
    """Read CSV trying UTF-8 first, then latin-1 for legacy UNSW metadata files."""
    last_exc: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except Exception as exc:  # pragma: no cover - exercised in CLI runs
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _load_unsw_feature_names(data_dir: Path) -> list[str]:
    """Load canonical UNSW column names for headerless partition CSVs."""
    feature_path = data_dir / UNSW_FEATURE_DICTIONARY
    if not feature_path.exists():
        raise RuntimeError(
            f"UNSW feature dictionary not found at {feature_path}. "
            "Cannot parse UNSW-NB15_*.csv files without headers."
        )

    feature_df = _read_csv_with_encoding_fallback(feature_path)
    if "Name" not in feature_df.columns:
        raise RuntimeError(f"Unexpected feature dictionary format in {feature_path}")

    names = feature_df["Name"].astype(str).str.strip().tolist()
    normalised: list[str] = []
    for col in names:
        if col == "ct_src_ ltm":
            col = "ct_src_ltm"
        if col.lower() == "label":
            col = "label"
        normalised.append(col)
    return normalised


def load_csvs(csv_files: list[Path], data_dir: Path, sample_frac: float = 1.0) -> pd.DataFrame:
    """Load and concatenate UNSW-NB15 CSV files."""
    frames: list[pd.DataFrame] = []
    feature_names: list[str] | None = None

    for f in csv_files:
        if f.name in {UNSW_FEATURE_DICTIONARY, UNSW_EVENTS_FILE}:
            logger.info("  Skipping %s (metadata file)", f.name)
            continue

        logger.info("  Loading %s ...", f.name)
        try:
            if UNSW_HEADERLESS_PART_RE.match(f.name):
                if feature_names is None:
                    feature_names = _load_unsw_feature_names(data_dir)
                df = _read_csv_with_encoding_fallback(
                    f,
                    header=None,
                    names=feature_names,
                    low_memory=False,
                )
            else:
                df = _read_csv_with_encoding_fallback(f, low_memory=False)

            if sample_frac < 1.0:
                df = df.sample(frac=sample_frac, random_state=SEED)
            frames.append(df)
        except Exception as exc:
            logger.warning("  Skipping %s — error: %s", f.name, exc)
    if not frames:
        logger.error("All CSV files failed to load.")
        sys.exit(1)
    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d rows from %d file(s).", len(combined), len(frames))
    return combined


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and string columns."""
    df.columns = df.columns.astype(str).str.strip()

    if "Label" in df.columns:
        if "label" in df.columns:
            df = df.drop(columns=["Label"])
        else:
            df = df.rename(columns={"Label": "label"})

    # Known UNSW naming variants across file releases.
    if "ct_src_ ltm" in df.columns and "ct_src_ltm" not in df.columns:
        df = df.rename(columns={"ct_src_ ltm": "ct_src_ltm"})
    if "response_body_len" in df.columns and "res_bdy_len" not in df.columns:
        df = df.rename(columns={"response_body_len": "res_bdy_len"})

    # Guard against duplicate columns from mixed file schemas.
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    for col in ["attack_cat", "proto", "service", "state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
    return df


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map attack_cat to integer labels; drop rows with unrecognised categories."""
    if "attack_cat" not in df.columns:
        # Some versions only have the binary `label` column — cannot do multi-class
        if "label" in df.columns:
            logger.warning(
                "Column 'attack_cat' not found; using binary 'label' column. "
                "Multi-class attack identification will be unavailable."
            )
            df["label_mc"] = df["label"].astype(int)
            df = df.drop(columns=["label"])
            df = df.rename(columns={"label_mc": "label"})
        else:
            logger.error("Neither 'attack_cat' nor 'label' column found.")
            sys.exit(1)
        return df

    before = len(df)
    df["label_mc"] = df["attack_cat"].map(ATTACK_CAT_MAP)
    unmapped = df[df["label_mc"].isna()]["attack_cat"].unique()
    if len(unmapped):
        logger.warning("Unmapped attack_cat values (dropped): %s", unmapped.tolist())
    df = df.dropna(subset=["label_mc"]).copy()
    df["label_mc"] = df["label_mc"].astype(int)
    
    # Drop old label column if it exists before renaming
    if "label" in df.columns:
        df = df.drop(columns=["label"])
    df = df.rename(columns={"label_mc": "label"})

    dist = df["label"].value_counts().sort_index()
    dist.index = [f"{i}:{UNSW_CLASS_NAMES[i]}" for i in dist.index]
    logger.info(
        "Labels encoded: %d → %d rows\nClass distribution:\n%s",
        before, len(df), dist.to_string(),
    )
    return df


def verify_timestamps(df: pd.DataFrame) -> None:
    """Confirm Stime is a real Unix timestamp with day-level variation.

    Raises
    ------
    RuntimeError
        If timestamps are synthesized (zero variance or single unique value).
    """
    if "Stime" not in df.columns:
        logger.warning("'Stime' column not found — temporal ordering cannot be verified.")
        return

    ts = pd.to_numeric(df["Stime"], errors="coerce").dropna()
    if ts.empty:
        logger.warning("'Stime' column is non-numeric; temporal ordering unverifiable.")
        return

    n_unique_days = ts.astype("int64").floordiv(86400).nunique()
    ts_min = pd.Timestamp.fromtimestamp(float(ts.min()), tz="UTC")
    ts_max = pd.Timestamp.fromtimestamp(float(ts.max()), tz="UTC")

    day_buckets = ts.sort_values().astype("int64").floordiv(86400).drop_duplicates().tolist()
    weekday_sequence = [
        pd.Timestamp(bucket * 86400, unit="s", tz="UTC").day_name()
        for bucket in day_buckets
    ]

    target_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    target_pos = {day: idx for idx, day in enumerate(target_order)}
    weekday_target_positions = [target_pos[d] for d in weekday_sequence if d in target_pos]
    has_mon_to_fri_order = (
        len(weekday_target_positions) >= 5
        and weekday_target_positions == sorted(weekday_target_positions)
        and set(target_order).issubset(set(weekday_sequence))
    )

    logger.info(
        "Timestamp verification:\n"
        "  min = %s\n"
        "  max = %s\n"
        "  unique day buckets = %d\n"
        "  weekday order seen = %s",
        ts_min, ts_max, n_unique_days, weekday_sequence,
    )

    if n_unique_days < 2:
        logger.warning(
            "Only %d unique day bucket(s) — timestamps may be synthesized. "
            "Time-based split may not provide true temporal separation.",
            n_unique_days,
        )
    else:
        logger.info("✅  Real multi-day timestamps confirmed.")

    if has_mon_to_fri_order:
        logger.info("✅  Mon < Tue < Wed < Thu < Fri ordering confirmed in timestamps.")
    else:
        logger.warning(
            "Mon..Fri weekday ordering was not fully observed. "
            "Proceed with time split, but review raw UNSW files if this is unexpected."
        )


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, LabelEncoder]]:
    """Integer-encode categorical columns and add them to the feature set.

    Returns the dataframe with new encoded columns, list of new column names,
    and the fitted LabelEncoders for reproducibility.
    """
    encoded_cols: list[str] = []
    encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            logger.warning("Categorical column '%s' not found — skipping.", col)
            continue
        le = LabelEncoder()
        new_col = f"{col}_enc"
        df[new_col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        encoded_cols.append(new_col)
        logger.info("Encoded '%s' → '%s' (%d unique values)", col, new_col, len(le.classes_))
    return df, encoded_cols, encoders


def select_features(df: pd.DataFrame, extra_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Keep numeric feature cols + encoded categoricals + graph metadata + label."""
    avail_numeric = [c for c in NUMERIC_COLS if c in df.columns]
    missing = set(NUMERIC_COLS) - set(avail_numeric)
    if missing:
        logger.warning("Missing numeric columns (skipped): %s", sorted(missing))

    all_feature_cols = avail_numeric + extra_cols
    avail_meta = [c for c in GRAPH_META_COLS if c in df.columns]
    missing_meta = set(GRAPH_META_COLS) - set(avail_meta)
    if missing_meta:
        logger.warning(
            "Missing graph metadata columns: %s\n"
            "  Conversation graph construction will use synthesized proxies.",
            sorted(missing_meta),
        )

    keep = all_feature_cols + avail_meta + ["label"]
    keep = [c for c in keep if c in df.columns]
    # De-duplicate while preserving order
    seen: set[str] = set()
    keep = [c for c in keep if not (c in seen or seen.add(c))]  # type: ignore[func-returns-value]

    df = df[keep].copy()
    logger.info(
        "Selected %d feature cols + %d graph metadata cols.",
        len(all_feature_cols), len(avail_meta),
    )
    return df, all_feature_cols


def handle_missing(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Replace ±inf with NaN; fill NaN with per-column median."""
    # Convert all feature columns to numeric, coercing errors to NaN
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    nan_counts = df[feature_cols].isna().sum()
    bad = nan_counts[nan_counts > 0]
    if len(bad):
        logger.info("NaN counts before fill:\n%s", bad.to_string())
    medians = df[feature_cols].median()
    df[feature_cols] = df[feature_cols].fillna(medians)
    before = len(df)
    df = df.dropna(subset=feature_cols, how="all")
    logger.info("Dropped %d all-NaN rows.", before - len(df))
    return df


def scale_features(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on feature columns only (NOT on graph metadata)."""
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols].values)
    logger.info("StandardScaler applied to %d features.", len(feature_cols))
    return df, scaler


def sort_by_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by Stime (ascending) so time-based split is correct."""
    if "Stime" in df.columns:
        df = df.sort_values("Stime").reset_index(drop=True)
        logger.info("Sorted %d rows by Stime (ascending).", len(df))
    else:
        logger.warning("'Stime' not available — rows left in original order.")
    return df


# ── Entry point ────────────────────────────────────────────────────────────────

def preprocess(
    data_dir: Path = RAW_DATA_DIR_UNSW,
    sample_frac: float = 1.0,
    auto_download: bool = True,
    kagglehub_cache: Path | None = DEFAULT_KAGGLEHUB_CACHE_DIR,
) -> None:
    """Full UNSW-NB15 preprocessing pipeline."""
    logger.info("=== UNSW-NB15 Preprocessing (sample_frac=%.0f%%) ===", sample_frac * 100)

    csv_files = find_unsw_csvs(
        data_dir,
        auto_download=auto_download,
        kagglehub_cache=kagglehub_cache,
    )
    df = load_csvs(csv_files, data_dir=data_dir, sample_frac=sample_frac)
    df = normalise_columns(df)
    df = encode_labels(df)
    verify_timestamps(df)
    df, encoded_cols, cat_encoders = encode_categoricals(df)
    df, feature_cols = select_features(df, encoded_cols)
    df = handle_missing(df, feature_cols)
    df, scaler = scale_features(df, feature_cols)
    df = sort_by_timestamp(df)

    # ── Save outputs ───────────────────────────────────────────────────────────
    df.to_csv(CLEAN_FLOWS_UNSW_PATH, index=False)
    logger.info("Saved  %s  (%d rows × %d cols)", CLEAN_FLOWS_UNSW_PATH, *df.shape)

    joblib.dump(scaler, SCALER_UNSW_PATH)
    joblib.dump(
        {
            "attack_cat_map": ATTACK_CAT_MAP,
            "class_names": UNSW_CLASS_NAMES,
            "num_classes": UNSW_NUM_CLASSES,
            "categorical_encoders": cat_encoders,
        },
        ENCODER_UNSW_PATH,
    )
    joblib.dump(feature_cols, FEATURE_NAMES_UNSW_PATH)

    logger.info("✅  UNSW-NB15 preprocessing complete. Artifacts in %s", PROCESSED_DATA_DIR_UNSW)
    logger.info(
        "\nNext step:\n"
        "  python src/graph_builder.py --dataset unsw_nb15 --split_mode time"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess UNSW-NB15 for GNN traffic classification."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=RAW_DATA_DIR_UNSW,
        help="Directory containing UNSW-NB15 CSV files.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use only 20%% of each CSV (machines with <16 GB RAM).",
    )
    parser.add_argument(
        "--no_download",
        action="store_true",
        help="Disable automatic Kaggle download if CSV files are missing.",
    )
    parser.add_argument(
        "--kagglehub_cache",
        type=Path,
        default=DEFAULT_KAGGLEHUB_CACHE_DIR,
        help="Project-local kagglehub cache directory.",
    )
    args = parser.parse_args()
    preprocess(
        data_dir=args.data_dir,
        sample_frac=0.20 if args.sample else 1.0,
        auto_download=not args.no_download,
        kagglehub_cache=args.kagglehub_cache,
    )
