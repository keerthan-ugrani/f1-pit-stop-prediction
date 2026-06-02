"""Data ingestion, validation, and standardization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig


@dataclass
class DatasetBundle:
    """Container for raw Kaggle inputs."""

    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    train_path: Path
    test_path: Path
    sample_submission_path: Path


def find_file(filename: str, root: str | Path) -> Path:
    """Find a file recursively under a root directory."""
    root = Path(root)
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def load_kaggle_data(config: PipelineConfig) -> DatasetBundle:
    """Load train, test, and sample submission CSV files from the input directory."""
    train_path = find_file("train.csv", config.input_dir)
    test_path = find_file("test.csv", config.input_dir)
    sample_path = find_file("sample_submission.csv", config.input_dir)

    return DatasetBundle(
        train=pd.read_csv(train_path),
        test=pd.read_csv(test_path),
        sample_submission=pd.read_csv(sample_path),
        train_path=train_path,
        test_path=test_path,
        sample_submission_path=sample_path,
    )


def validate_schema(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    config: PipelineConfig,
) -> None:
    """Validate the expected data contract before training."""
    expected_train_cols = config.raw_features + [config.target_col]
    expected_test_cols = config.raw_features

    missing_train = sorted(set(expected_train_cols) - set(train_df.columns))
    missing_test = sorted(set(expected_test_cols) - set(test_df.columns))

    if missing_train:
        raise ValueError(f"Missing columns in train.csv: {missing_train}")
    if missing_test:
        raise ValueError(f"Missing columns in test.csv: {missing_test}")
    if config.target_col in test_df.columns:
        raise ValueError(f"Target column {config.target_col} should not be present in test.csv")
    if config.id_col not in sample_df.columns:
        raise ValueError(f"{config.id_col} is missing from sample_submission.csv")
    if config.target_col not in sample_df.columns:
        raise ValueError(f"{config.target_col} is missing from sample_submission.csv")
    if train_df[config.id_col].duplicated().any():
        raise ValueError("Duplicate IDs found in train.csv")
    if test_df[config.id_col].duplicated().any():
        raise ValueError("Duplicate IDs found in test.csv")

    unique_targets = set(train_df[config.target_col].dropna().unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target must be binary. Found values: {sorted(unique_targets)}")


def standardize_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rename raw columns into cleaner internal feature names."""
    return (
        train_df.rename(columns=config.column_rename_map).copy(),
        test_df.rename(columns=config.column_rename_map).copy(),
    )


def data_quality_report(df: pd.DataFrame, target_col: str | None = None) -> dict[str, object]:
    """Return a compact data-quality summary suitable for logging."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col and target_col in numeric_cols:
        numeric_cols.remove(target_col)

    object_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    report: dict[str, object] = {
        "shape": df.shape,
        "missing_values": df.isna().sum().loc[lambda s: s > 0].sort_values(ascending=False).to_dict(),
        "dtype_counts": df.dtypes.astype(str).value_counts().to_dict(),
        "categorical_cardinality": df[object_cols].nunique().sort_values(ascending=False).to_dict()
        if object_cols
        else {},
    }

    if target_col:
        report["target_distribution"] = df[target_col].value_counts(normalize=True).to_dict()
    return report
