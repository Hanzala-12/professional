"""
generate_tables.py
──────────────────
Produce the four results tables required by the paper.

Table 1 — Main results
    7 models × 2 datasets × 5 seeds
    Columns: Model, Macro F1 mean±std, 95% CI, Accuracy, Bot F1, p-value vs MLP

Table 2 — Graph ablation
    MLP (no graph) vs GAT (kNN broken) vs GAT (conversation real) vs E-GraphSAGE
    On both datasets

Table 3 — Conversation density
    Min flows per conversation: 2, 5, 10, 20
    How sparsity affects GNN F1

Table 4 — Prior work comparison
    E-GraphSAGE vs GAT (conv) on UNSW-NB15

Usage
-----
    python src/generate_tables.py --split_mode time --window_size 30
    python src/generate_tables.py --split_mode time --window_size 30 --dataset unsw_nb15
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import ttest_ind as _scipy_ttest
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
TABLES_DIR = ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS = ["gnn", "egraphsage", "mlp", "cnn1d", "tabtransformer", "rf", "xgboost", "lightgbm"]
DATASETS = ["unsw_nb15", "cicids2017"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ci95(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        v = float(arr[0]) if arr.size == 1 else float("nan")
        return v, v
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    hw = 1.96 * std / np.sqrt(arr.size)
    return mean - hw, mean + hw


def _welch_p(a: list[float], b: list[float]) -> float | None:
    if not _HAS_SCIPY or len(a) < 2 or len(b) < 2:
        return None
    _, p = _scipy_ttest(np.asarray(a), np.asarray(b), equal_var=False)
    return float(p)


def _load_runs(split_mode: str, window_size: int, dataset: str | None = None) -> pd.DataFrame:
    """Load all run JSON files matching split_mode and window_size."""
    pattern = str(RUNS_DIR / f"*_seed*_{split_mode}_w{window_size}.json")
    files = sorted(glob.glob(pattern))
    if not files:
        logger.warning("No run files found matching: %s", pattern)
        return pd.DataFrame()

    rows: list[dict] = []
    for path in files:
        with open(path, encoding="utf-8") as fh:
            row = json.load(fh)
        if dataset is not None:
            row_ds = row.get("dataset", "unsw_nb15")
            if row_ds != dataset:
                continue
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    logger.info("Loaded %d run records (dataset filter=%s)", len(df), dataset)
    return df


def _aggregate(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    """Aggregate metrics: mean, std, 95% CI per group."""
    records: list[dict] = []
    for keys, grp in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: dict = dict(zip(group_cols, keys))
        for m in metric_cols:
            vals = grp[m].dropna().tolist()
            if not vals:
                rec[f"{m}_mean"] = float("nan")
                rec[f"{m}_std"] = float("nan")
                rec[f"{m}_ci_low"] = float("nan")
                rec[f"{m}_ci_high"] = float("nan")
                rec[f"{m}_n"] = 0
                continue
            arr = np.asarray(vals, dtype=float)
            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ci_low, ci_high = _ci95(vals)
            rec[f"{m}_mean"] = round(mean, 4)
            rec[f"{m}_std"] = round(std, 4)
            rec[f"{m}_ci_low"] = round(ci_low, 4)
            rec[f"{m}_ci_high"] = round(ci_high, 4)
            rec[f"{m}_n"] = len(arr)
        records.append(rec)
    return pd.DataFrame(records)


def _fmt_mean_std(row: pd.Series, metric: str) -> str:
    mean = row.get(f"{metric}_mean", float("nan"))
    std = row.get(f"{metric}_std", float("nan"))
    if np.isnan(mean):
        return "—"
    if np.isnan(std):
        return f"{mean:.4f}"
    return f"{mean:.4f}±{std:.4f}"


def _fmt_ci(row: pd.Series, metric: str) -> str:
    lo = row.get(f"{metric}_ci_low", float("nan"))
    hi = row.get(f"{metric}_ci_high", float("nan"))
    if np.isnan(lo) or np.isnan(hi):
        return "—"
    return f"[{lo:.4f}, {hi:.4f}]"


# ── Table 1 — Main results ────────────────────────────────────────────────────

def table1_main_results(df: pd.DataFrame) -> pd.DataFrame:
    """7 models × 2 datasets × 5 seeds.

    Columns: Model, Dataset, Macro F1 mean±std, 95% CI, Accuracy, Bot F1, p-value vs MLP
    """
    if df.empty:
        logger.warning("Table 1: no data available.")
        return pd.DataFrame()

    metrics = ["overall_f1", "accuracy", "bot_f1"]
    group_cols = ["model", "dataset"] if "dataset" in df.columns else ["model"]
    agg = _aggregate(df, group_cols, metrics)

    # Compute p-value vs MLP baseline per dataset
    p_col: list[float | None] = []
    for _, row in agg.iterrows():
        ds = row.get("dataset", None)
        model = row["model"]
        if model == "mlp":
            p_col.append(None)
            continue
        # Get MLP values for same dataset
        mlp_mask = (df["model"] == "mlp")
        if ds is not None and "dataset" in df.columns:
            mlp_mask = mlp_mask & (df["dataset"] == ds)
            model_mask = (df["model"] == model) & (df["dataset"] == ds)
        else:
            model_mask = df["model"] == model
        mlp_vals = df.loc[mlp_mask, "overall_f1"].dropna().tolist()
        model_vals = df.loc[model_mask, "overall_f1"].dropna().tolist()
        p_col.append(_welch_p(model_vals, mlp_vals))

    agg["p_vs_mlp"] = [f"{p:.4f}" if p is not None else "—" for p in p_col]

    # Format display columns
    display = agg[group_cols].copy()
    display["Macro F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "overall_f1"), axis=1)
    display["95% CI"] = agg.apply(lambda r: _fmt_ci(r, "overall_f1"), axis=1)
    display["Accuracy mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "accuracy"), axis=1)
    display["Bot F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "bot_f1"), axis=1)
    display["p-value vs MLP"] = agg["p_vs_mlp"]
    display["n_seeds"] = agg["overall_f1_n"]

    out_path = TABLES_DIR / "table1_main_results.csv"
    display.to_csv(out_path, index=False)
    logger.info("Table 1 saved → %s", out_path)
    return display


# ── Table 2 — Graph ablation ──────────────────────────────────────────────────

def table2_graph_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """MLP (no graph) vs GAT (kNN broken) vs GAT (conversation real) vs E-GraphSAGE.

    Ablation models: mlp, gnn, egraphsage
    (kNN broken baseline is gnn trained on cicids2017 legacy graph)
    """
    if df.empty:
        logger.warning("Table 2: no data available.")
        return pd.DataFrame()

    ablation_models = ["mlp", "gnn", "egraphsage"]
    ablation_df = df[df["model"].isin(ablation_models)].copy()

    if ablation_df.empty:
        logger.warning("Table 2: no ablation model runs found.")
        return pd.DataFrame()

    metrics = ["overall_f1", "accuracy", "bot_f1"]
    group_cols = ["model", "dataset"] if "dataset" in ablation_df.columns else ["model"]
    agg = _aggregate(ablation_df, group_cols, metrics)

    display = agg[group_cols].copy()
    display["Condition"] = agg["model"].map({
        "mlp": "A: MLP (no graph)",
        "gnn": "C: GAT (conversation graph)",
        "egraphsage": "E-GraphSAGE (prior work)",
    }).fillna(agg["model"])
    display["Macro F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "overall_f1"), axis=1)
    display["95% CI"] = agg.apply(lambda r: _fmt_ci(r, "overall_f1"), axis=1)
    display["Accuracy mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "accuracy"), axis=1)
    display["Bot F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "bot_f1"), axis=1)
    display["n_seeds"] = agg["overall_f1_n"]

    out_path = TABLES_DIR / "table2_graph_ablation.csv"
    display.to_csv(out_path, index=False)
    logger.info("Table 2 saved → %s", out_path)
    return display


# ── Table 3 — Conversation density ───────────────────────────────────────────

def table3_conversation_density(df: pd.DataFrame) -> pd.DataFrame:
    """Min flows per conversation: 2, 5, 10, 20 — effect on GNN F1.

    This table requires runs with a 'min_conv_size' field in the JSON.
    If not present, generates a placeholder with instructions.
    """
    if df.empty or "min_conv_size" not in df.columns:
        logger.warning(
            "Table 3: 'min_conv_size' column not found in run files. "
            "Re-run experiments with --min_conv_size 2 5 10 20 to populate this table."
        )
        placeholder = pd.DataFrame({
            "min_conv_size": [2, 5, 10, 20],
            "model": ["gnn"] * 4,
            "Macro F1 mean±std": ["(run experiments)"] * 4,
            "95% CI": ["—"] * 4,
            "n_edges_approx": ["—"] * 4,
            "note": [
                "Run: python run_all.py --min_conv_size 2",
                "Run: python run_all.py --min_conv_size 5",
                "Run: python run_all.py --min_conv_size 10",
                "Run: python run_all.py --min_conv_size 20",
            ],
        })
        out_path = TABLES_DIR / "table3_conversation_density.csv"
        placeholder.to_csv(out_path, index=False)
        logger.info("Table 3 placeholder saved → %s", out_path)
        return placeholder

    gnn_df = df[(df["model"] == "gnn")].copy()
    metrics = ["overall_f1", "bot_f1"]
    agg = _aggregate(gnn_df, ["min_conv_size", "dataset"], metrics)

    display = agg[["min_conv_size", "dataset"]].copy()
    display["Macro F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "overall_f1"), axis=1)
    display["95% CI"] = agg.apply(lambda r: _fmt_ci(r, "overall_f1"), axis=1)
    display["Bot F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "bot_f1"), axis=1)
    display["n_seeds"] = agg["overall_f1_n"]

    out_path = TABLES_DIR / "table3_conversation_density.csv"
    display.to_csv(out_path, index=False)
    logger.info("Table 3 saved → %s", out_path)
    return display


# ── Table 4 — Prior work comparison ──────────────────────────────────────────

def table4_prior_work(df: pd.DataFrame) -> pd.DataFrame:
    """E-GraphSAGE vs GAT (conv) on UNSW-NB15.

    Same split, same seeds, same evaluation protocol.
    """
    if df.empty:
        logger.warning("Table 4: no data available.")
        return pd.DataFrame()

    prior_models = ["gnn", "egraphsage"]
    mask = df["model"].isin(prior_models)
    if "dataset" in df.columns:
        mask = mask & (df["dataset"] == "unsw_nb15")
    prior_df = df[mask].copy()

    if prior_df.empty:
        logger.warning("Table 4: no prior-work model runs found for unsw_nb15.")
        return pd.DataFrame()

    metrics = ["overall_f1", "accuracy", "bot_f1"]
    group_cols = ["model"]
    agg = _aggregate(prior_df, group_cols, metrics)

    # Welch t-test between gnn and egraphsage
    gnn_vals = prior_df[prior_df["model"] == "gnn"]["overall_f1"].dropna().tolist()
    sage_vals = prior_df[prior_df["model"] == "egraphsage"]["overall_f1"].dropna().tolist()
    p_gnn_vs_sage = _welch_p(gnn_vals, sage_vals)

    display = agg[["model"]].copy()
    display["Reference"] = agg["model"].map({
        "gnn": "This work — GAT (conversation graph)",
        "egraphsage": "Chang & Branco (2021) — E-GraphSAGE",
    }).fillna(agg["model"])
    display["Macro F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "overall_f1"), axis=1)
    display["95% CI"] = agg.apply(lambda r: _fmt_ci(r, "overall_f1"), axis=1)
    display["Accuracy mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "accuracy"), axis=1)
    display["Bot F1 mean±std"] = agg.apply(lambda r: _fmt_mean_std(r, "bot_f1"), axis=1)
    display["n_seeds"] = agg["overall_f1_n"]
    display["p-value (Welch)"] = f"{p_gnn_vs_sage:.4f}" if p_gnn_vs_sage is not None else "—"

    out_path = TABLES_DIR / "table4_prior_work.csv"
    display.to_csv(out_path, index=False)
    logger.info("Table 4 saved → %s", out_path)
    return display


# ── Inference latency benchmark ───────────────────────────────────────────────

def benchmark_inference_latency(
    model_type: str = "gnn",
    seed: int = 42,
    dataset: str = "unsw_nb15",
    n_trials: int = 100,
) -> dict[str, float]:
    """Time single-flow classification end-to-end.

    Returns timing stats in milliseconds.
    Must be under 100ms per the TODO requirement.
    """
    import time

    import torch
    from model import get_model

    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from config import get_dataset_config, get_model_path
        from model import get_model as _get_model

        cfg = get_dataset_config(dataset)
        num_classes = int(cfg["num_classes"])

        # Try to load a real model; fall back to random weights
        model_path = get_model_path(model_type=model_type, seed=seed)
        model = _get_model(model_type=model_type, num_features=39, num_classes=num_classes)
        if model_path.exists():
            device = torch.device("cpu")
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()

        x = torch.randn(1, 39)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)  # self-loop for isolated flow

        # Warm-up
        with torch.no_grad():
            for _ in range(10):
                model(x, edge_index)

        # Timed trials
        times_ms: list[float] = []
        with torch.no_grad():
            for _ in range(n_trials):
                t0 = time.perf_counter()
                model(x, edge_index)
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0)

        stats = {
            "model": model_type,
            "n_trials": n_trials,
            "mean_ms": round(float(np.mean(times_ms)), 3),
            "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "p99_ms": round(float(np.percentile(times_ms, 99)), 3),
            "max_ms": round(float(np.max(times_ms)), 3),
            "under_100ms": bool(float(np.percentile(times_ms, 99)) < 100.0),
        }

        latency_path = TABLES_DIR / "inference_latency.csv"
        pd.DataFrame([stats]).to_csv(latency_path, index=False)
        logger.info(
            "Inference latency: mean=%.2fms p99=%.2fms under_100ms=%s → %s",
            stats["mean_ms"], stats["p99_ms"], stats["under_100ms"], latency_path,
        )
        return stats

    except Exception as exc:
        logger.warning("Latency benchmark failed: %s", exc)
        return {"error": str(exc)}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper results tables")
    parser.add_argument("--split_mode", default="time", choices=["random", "time", "host"])
    parser.add_argument("--window_size", type=int, default=30)
    parser.add_argument("--dataset", default=None, choices=["unsw_nb15", "cicids2017", None])
    parser.add_argument("--latency_model", default="gnn", help="Model to benchmark for latency")
    parser.add_argument("--latency_seed", type=int, default=42)
    parser.add_argument("--latency_trials", type=int, default=100)
    parser.add_argument("--skip_latency", action="store_true")
    args = parser.parse_args()

    df = _load_runs(split_mode=args.split_mode, window_size=args.window_size, dataset=args.dataset)

    t1 = table1_main_results(df)
    t2 = table2_graph_ablation(df)
    t3 = table3_conversation_density(df)
    t4 = table4_prior_work(df)

    if not args.skip_latency:
        benchmark_inference_latency(
            model_type=args.latency_model,
            seed=args.latency_seed,
            dataset=args.dataset or "unsw_nb15",
            n_trials=args.latency_trials,
        )

    logger.info("All tables written to %s", TABLES_DIR)

    # Print summary to stdout
    for name, tbl in [("Table 1", t1), ("Table 2", t2), ("Table 3", t3), ("Table 4", t4)]:
        if tbl is not None and not tbl.empty:
            print(f"\n{'='*72}")
            print(f"{name}")
            print("=" * 72)
            print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()
