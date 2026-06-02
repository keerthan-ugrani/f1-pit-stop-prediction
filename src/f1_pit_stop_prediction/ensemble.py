"""Ensemble and prediction-fusion utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import PipelineConfig


def auc_to_weights(score_dict: dict[str, float], temperature: float = 100) -> dict[str, float]:
    """Convert model AUCs into softmax-like blending weights."""
    model_names = list(score_dict.keys())
    scores = np.array([score_dict[m] for m in model_names])
    raw_weights = np.exp((scores - scores.max()) * temperature)
    weights = raw_weights / raw_weights.sum()
    return dict(zip(model_names, weights))


def weighted_blend(
    prediction_dict: dict[str, np.ndarray],
    weights: dict[str, float],
    config: PipelineConfig,
) -> np.ndarray:
    """Blend probabilities using provided model weights."""
    output = np.zeros(len(next(iter(prediction_dict.values()))))
    for model_name, weight in weights.items():
        output += weight * prediction_dict[model_name]
    return np.clip(output, config.clip_low, config.clip_high)


def rank_average(
    prediction_dict: dict[str, np.ndarray],
    config: PipelineConfig,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Average model predictions after converting them to normalized ranks."""
    model_names = list(prediction_dict.keys())
    rank_matrix = []
    for model_name in model_names:
        pred = prediction_dict[model_name]
        ranks = rankdata(pred, method="average")
        ranks = (ranks - 1) / (len(ranks) - 1)
        rank_matrix.append(ranks)

    rank_matrix_np = np.vstack(rank_matrix)
    if weights is None:
        weights_array = np.ones(len(model_names)) / len(model_names)
    else:
        weights_array = np.array([weights[m] for m in model_names])
        weights_array = weights_array / weights_array.sum()

    output = np.average(rank_matrix_np, axis=0, weights=weights_array)
    return np.clip(output, config.clip_low, config.clip_high)


def normalized_rank(values: np.ndarray) -> np.ndarray:
    """Convert values into normalized ranks from 0 to 1."""
    ranks = rankdata(values, method="average")
    return (ranks - 1) / (len(ranks) - 1)


def rank_remap_blend(
    anchor: np.ndarray,
    support: np.ndarray,
    config: PipelineConfig,
    support_weight: float = 0.05,
) -> np.ndarray:
    """Use support predictions to slightly adjust anchor ordering while keeping anchor distribution."""
    anchor_rank = normalized_rank(anchor)
    support_rank = normalized_rank(support)
    blended_rank = (1 - support_weight) * anchor_rank + support_weight * support_rank
    order = np.argsort(blended_rank, kind="mergesort")
    sorted_anchor_values = np.sort(anchor)
    output = np.empty_like(anchor, dtype=float)
    output[order] = sorted_anchor_values
    return np.clip(output, config.clip_low, config.clip_high)


def confidence_gated_blend(
    anchor: np.ndarray,
    support: np.ndarray,
    config: PipelineConfig,
    weight: float = 0.10,
    low: float = 0.05,
    high: float = 0.95,
) -> np.ndarray:
    """Only blend anchor predictions where the anchor model is uncertain."""
    blended = (1 - weight) * anchor + weight * support
    output = anchor.copy()
    uncertainty_mask = (anchor >= low) & (anchor <= high)
    output[uncertainty_mask] = blended[uncertainty_mask]
    return np.clip(output, config.clip_low, config.clip_high)


def train_stacker_oof(
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[Any, Any]],
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train a cross-validated Logistic Regression stacker."""
    stack_oof = np.zeros(len(oof_df))
    stack_test = np.zeros(len(test_df))
    fold_scores: list[float] = []

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        print(f"Training stacker fold {fold}")
        x_train = oof_df.iloc[train_idx]
        x_valid = oof_df.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        stacker = LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=config.seed + fold,
        )
        stacker.fit(x_train, y_train)
        valid_pred = stacker.predict_proba(x_valid)[:, 1]
        test_pred = stacker.predict_proba(test_df)[:, 1]
        stack_oof[valid_idx] = valid_pred
        stack_test += test_pred / len(splits)
        fold_scores.append(roc_auc_score(y_valid, valid_pred))

    return (
        np.clip(stack_oof, config.clip_low, config.clip_high),
        np.clip(stack_test, config.clip_low, config.clip_high),
        fold_scores,
    )


def build_ensemble_candidates(
    oof_predictions: dict[str, np.ndarray],
    test_predictions: dict[str, np.ndarray],
    model_auc_scores: dict[str, float],
    y: pd.Series,
    splits: list[tuple[Any, Any]],
    config: PipelineConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], pd.DataFrame, dict[str, float]]:
    """Create individual and blended candidates and score them by OOF AUC."""
    oof_df = pd.DataFrame(oof_predictions)
    test_pred_df = pd.DataFrame(test_predictions)
    blend_weights = auc_to_weights(model_auc_scores, temperature=100)

    weighted_oof = weighted_blend(oof_predictions, blend_weights, config)
    weighted_test = weighted_blend(test_predictions, blend_weights, config)
    rank_oof = rank_average(oof_predictions, config, blend_weights)
    rank_test = rank_average(test_predictions, config, blend_weights)

    best_model_name = max(model_auc_scores, key=model_auc_scores.get)
    anchor_oof = oof_predictions[best_model_name]
    anchor_test = test_predictions[best_model_name]

    rank_remap_oof = rank_remap_blend(anchor_oof, weighted_oof, config, support_weight=0.05)
    rank_remap_test = rank_remap_blend(anchor_test, weighted_test, config, support_weight=0.05)
    gated_oof = confidence_gated_blend(anchor_oof, weighted_oof, config, weight=0.10, low=0.05, high=0.95)
    gated_test = confidence_gated_blend(anchor_test, weighted_test, config, weight=0.10, low=0.05, high=0.95)
    stack_oof, stack_test, _ = train_stacker_oof(oof_df, test_pred_df, y, splits, config)

    candidate_oof: dict[str, np.ndarray] = {}
    candidate_test: dict[str, np.ndarray] = {}

    for model_name in oof_predictions:
        candidate_oof[f"single_{model_name}"] = oof_predictions[model_name]
        candidate_test[f"single_{model_name}"] = test_predictions[model_name]

    candidate_oof["weighted_probability_blend"] = weighted_oof
    candidate_test["weighted_probability_blend"] = weighted_test
    candidate_oof["rank_average_blend"] = rank_oof
    candidate_test["rank_average_blend"] = rank_test
    candidate_oof["rank_remap_blend"] = rank_remap_oof
    candidate_test["rank_remap_blend"] = rank_remap_test
    candidate_oof["confidence_gated_blend"] = gated_oof
    candidate_test["confidence_gated_blend"] = gated_test
    candidate_oof["logistic_stacking"] = stack_oof
    candidate_test["logistic_stacking"] = stack_test

    candidate_scores_df = pd.DataFrame(
        [
            {"candidate": name, "oof_auc": roc_auc_score(y, pred)}
            for name, pred in candidate_oof.items()
        ]
    ).sort_values("oof_auc", ascending=False)

    return candidate_oof, candidate_test, candidate_scores_df, blend_weights
