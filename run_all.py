"""
Single-command pipeline entrypoint.

Example:
  python run_all.py \
    --dataset unsw_nb15 \
    --model all \
    --seeds 42 43 44 45 46 \
    --split_mode time \
    --eval_mode inductive
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import ALL_MODEL_TYPES  # noqa: E402


def run_step(cmd: list[str]) -> None:
    print("[run_all]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-command encrypted traffic experiment pipeline")
    parser.add_argument("--dataset", default="unsw_nb15", choices=["unsw_nb15", "cicids2017"])
    parser.add_argument(
        "--model",
        default="all",
        help="Model list: 'all' or comma-separated values (e.g., gnn,mlp,rf)",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--split_mode", default="time", choices=["random", "time", "host"])
    parser.add_argument("--eval_mode", default="inductive", choices=["inductive", "transductive"])
    parser.add_argument("--window_size", type=int, default=30)
    parser.add_argument("--max_epochs", type=int, default=60)
    parser.add_argument("--sample", action="store_true", help="Use sampled preprocessing mode")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional UNSW raw CSV directory")
    parser.add_argument(
        "--kagglehub_cache",
        type=str,
        default=str(ROOT / ".cache" / "kagglehub"),
        help="Project-local kagglehub cache directory used for UNSW downloads",
    )
    parser.add_argument(
        "--no_download",
        action="store_true",
        help="Disable automatic UNSW kagglehub download when CSVs are missing",
    )
    args = parser.parse_args()

    py = sys.executable

    if args.dataset == "unsw_nb15":
        preprocess_cmd = [py, "src/preprocess_unsw.py"]
        if args.data_dir:
            preprocess_cmd.extend(["--data_dir", args.data_dir])
        if args.kagglehub_cache:
            preprocess_cmd.extend(["--kagglehub_cache", args.kagglehub_cache])
        if args.no_download:
            preprocess_cmd.append("--no_download")
        if args.sample:
            preprocess_cmd.append("--sample")
    else:
        preprocess_cmd = [py, "src/preprocess.py"]
        if args.sample:
            preprocess_cmd.append("--sample")

    run_step(preprocess_cmd)

    graph_cmd = [
        py,
        "src/graph_builder.py",
        "--dataset",
        args.dataset,
        "--split_mode",
        args.split_mode,
        "--window_size",
        str(args.window_size),
    ]
    run_step(graph_cmd)

    models_arg = ",".join(ALL_MODEL_TYPES) if args.model == "all" else args.model
    seeds_arg = ",".join(str(seed) for seed in args.seeds)

    run_step(
        [
            py,
            "src/run_experiments.py",
            "--models",
            models_arg,
            "--seeds",
            seeds_arg,
            "--dataset",
            args.dataset,
            "--eval_mode",
            args.eval_mode,
            "--split_mode",
            args.split_mode,
            "--window_size",
            str(args.window_size),
            "--max_epochs",
            str(args.max_epochs),
        ]
    )

    run_step(
        [
            py,
            "src/evaluate.py",
            "--significance_only",
            "--dataset",
            args.dataset,
            "--eval_mode",
            args.eval_mode,
            "--split_mode",
            args.split_mode,
            "--window_size",
            str(args.window_size),
        ]
    )

    run_step(
        [
            py,
            "src/generate_tables.py",
            "--split_mode",
            args.split_mode,
            "--window_size",
            str(args.window_size),
            "--dataset",
            args.dataset,
        ]
    )

    print("[run_all] pipeline complete")


if __name__ == "__main__":
    main()
