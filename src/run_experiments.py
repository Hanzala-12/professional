"""
run_experiments.py
Utility to run multi-seed experiments and write significance reports.
"""

from __future__ import annotations

import argparse
import logging

from config import ALL_MODEL_TYPES
from evaluate import generate_significance_report
from train import train_one_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_seed_list(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-10 seed experiment suites")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(ALL_MODEL_TYPES),
        help="Comma-separated model list",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44,45,46",
        help="Comma-separated seed list (recommended 5-10 seeds)",
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        default="time",
        choices=["random", "time", "host"],
        help="Evaluation split strategy",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="unsw_nb15",
        choices=["unsw_nb15", "cicids2017"],
        help="Dataset to train/evaluate on",
    )
    parser.add_argument(
        "--eval_mode",
        type=str,
        default="inductive",
        choices=["inductive", "transductive"],
        help="Evaluation protocol",
    )
    parser.add_argument("--window_size", type=int, default=30)
    parser.add_argument("--max_epochs", type=int, default=60)
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = parse_seed_list(args.seeds)

    logger.info("Running experiment suite: models=%s seeds=%s", models, seeds)

    for model_type in models:
        for seed in seeds:
            try:
                train_one_model(
                    model_type=model_type,
                    seed=seed,
                    dataset=args.dataset,
                    eval_mode=args.eval_mode,
                    split_mode=args.split_mode,
                    window_size=args.window_size,
                    max_epochs=args.max_epochs,
                )
            except Exception as exc:
                logger.warning("Skipping model=%s seed=%d because %s", model_type, seed, exc)

    generate_significance_report(
        split_mode=args.split_mode,
        window_size=args.window_size,
        dataset=args.dataset,
    )
    logger.info("Experiment suite complete")


if __name__ == "__main__":
    main()
