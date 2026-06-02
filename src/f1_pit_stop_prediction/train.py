"""Training routines for base models."""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from .config import PipelineConfig
from .models import CATBOOST_AVAILABLE, CatBoostClassifier, get_model, get_model_list
from .preprocessing import build_logistic_preprocessor, build_tree_preprocessor, prepare_catboost_frame


def train_catboost_oof(
    x: pd.DataFrame,
    y: pd.Series,
    x_test: pd.DataFrame,
    splits: list[tuple[Any, Any]],
    categorical_cols: list[str],
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train CatBoost with native categorical handling and return OOF/test predictions."""
    if not CATBOOST_AVAILABLE or CatBoostClassifier is None:
        raise ImportError("catboost is not installed")

    x_cb = prepare_catboost_frame(x, categorical_cols)
    x_test_cb = prepare_catboost_frame(x_test, categorical_cols)
    cat_feature_indices = [x_cb.columns.get_loc(col) for col in categorical_cols]

    oof = np.zeros(len(x_cb))
    test_pred = np.zeros(len(x_test_cb))
    fold_scores: list[float] = []

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        print(f"Training CatBoost fold {fold}")
        x_train, x_valid = x_cb.iloc[train_idx], x_cb.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=2500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=5,
            random_seed=config.seed + fold,
            verbose=300,
        )
        model.fit(
            x_train,
            y_train,
            cat_features=cat_feature_indices,
            eval_set=(x_valid, y_valid),
            use_best_model=True,
            early_stopping_rounds=200,
        )

        valid_pred = model.predict_proba(x_valid)[:, 1]
        test_pred += model.predict_proba(x_test_cb)[:, 1] / len(splits)
        oof[valid_idx] = valid_pred
        fold_scores.append(roc_auc_score(y_valid, valid_pred))
        del model
        gc.collect()

    return (
        np.clip(oof, config.clip_low, config.clip_high),
        np.clip(test_pred, config.clip_low, config.clip_high),
        fold_scores,
    )


def train_encoded_model_oof(
    model_name: str,
    x: pd.DataFrame,
    y: pd.Series,
    x_test: pd.DataFrame,
    splits: list[tuple[Any, Any]],
    numeric_cols: list[str],
    categorical_cols: list[str],
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train one encoded model using cross-validation."""
    oof = np.zeros(len(x))
    test_pred = np.zeros(len(x_test))
    fold_scores: list[float] = []

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        print(f"Training {model_name} fold {fold}")
        x_train = x.iloc[train_idx].copy()
        x_valid = x.iloc[valid_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_valid = y.iloc[valid_idx].copy()

        if model_name == "logistic":
            preprocessor = build_logistic_preprocessor(numeric_cols, categorical_cols)
        else:
            preprocessor = build_tree_preprocessor(numeric_cols, categorical_cols)

        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", get_model(model_name, config.seed + fold)),
            ]
        )

        model.fit(x_train, y_train)
        valid_pred = np.clip(model.predict_proba(x_valid)[:, 1], config.clip_low, config.clip_high)
        test_fold_pred = np.clip(model.predict_proba(x_test)[:, 1], config.clip_low, config.clip_high)

        oof[valid_idx] = valid_pred
        test_pred += test_fold_pred / len(splits)
        fold_scores.append(roc_auc_score(y_valid, valid_pred))
        del model
        gc.collect()

    return (
        np.clip(oof, config.clip_low, config.clip_high),
        np.clip(test_pred, config.clip_low, config.clip_high),
        fold_scores,
    )


def train_all_models(
    x: pd.DataFrame,
    y: pd.Series,
    x_test: pd.DataFrame,
    splits: list[tuple[Any, Any]],
    numeric_cols: list[str],
    categorical_cols: list[str],
    config: PipelineConfig,
    model_list: list[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[float]], dict[str, float]]:
    """Train all configured models and collect predictions and scores."""
    model_list = model_list or get_model_list()
    oof_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    fold_score_log: dict[str, list[float]] = {}
    model_auc_scores: dict[str, float] = {}

    for model_name in model_list:
        print("=" * 80)
        print(f"Training model: {model_name}")
        print("=" * 80)

        if model_name == "catboost":
            oof, test_pred, fold_scores = train_catboost_oof(
                x=x,
                y=y,
                x_test=x_test,
                splits=splits,
                categorical_cols=categorical_cols,
                config=config,
            )
        else:
            oof, test_pred, fold_scores = train_encoded_model_oof(
                model_name=model_name,
                x=x,
                y=y,
                x_test=x_test,
                splits=splits,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                config=config,
            )

        oof_predictions[model_name] = np.clip(oof, config.clip_low, config.clip_high)
        test_predictions[model_name] = np.clip(test_pred, config.clip_low, config.clip_high)
        fold_score_log[model_name] = fold_scores
        model_auc_scores[model_name] = roc_auc_score(y, oof_predictions[model_name])

    return oof_predictions, test_predictions, fold_score_log, model_auc_scores
