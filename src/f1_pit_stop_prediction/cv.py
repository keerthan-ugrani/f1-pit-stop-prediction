"""Cross-validation split creation."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .config import PipelineConfig


def make_cv_splits(
    x: pd.DataFrame,
    y: pd.Series,
    train_source_df: pd.DataFrame,
    config: PipelineConfig,
) -> list[tuple[object, object]]:
    """Create StratifiedKFold or race-grouped splits."""
    strategy = config.cv_strategy

    if strategy == "group_race":
        group_col = config.group_col
        if group_col in train_source_df.columns and train_source_df[group_col].nunique() >= config.n_splits:
            groups = train_source_df[group_col].astype(str)
            cv = GroupKFold(n_splits=config.n_splits)
            return list(cv.split(x, y, groups))

    cv = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.seed)
    return list(cv.split(x, y))
