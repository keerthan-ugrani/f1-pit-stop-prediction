"""CLI entry point for training the F1 pit-stop prediction pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allows running `python scripts/train.py` from a cloned repo without installing it first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from f1_pit_stop_prediction.config import PipelineConfig
from f1_pit_stop_prediction.pipeline import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the F1 pit-stop prediction pipeline.")
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input"), help="Directory containing train/test/sample CSVs.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Directory where artifacts are written.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of CV folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--cv-strategy",
        choices=["stratified", "group_race"],
        default="stratified",
        help="Cross-validation strategy.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model list, e.g. --models lightgbm xgboost extratrees logistic",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        seed=args.seed,
        cv_strategy=args.cv_strategy,
    )
    result = run_training_pipeline(config=config, model_list=args.models)
    print("Training complete.")
    print(f"Best candidate: {result['best_candidate']}")
    print(f"Best OOF AUC: {result['best_oof_auc']:.6f}")
    print(f"Submission: {result['submission_path']}")


if __name__ == "__main__":
    main()
