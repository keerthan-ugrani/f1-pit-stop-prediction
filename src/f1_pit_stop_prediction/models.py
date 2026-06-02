"""Model factory and optional dependency detection."""

from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    CatBoostClassifier = None  # type: ignore[assignment]
    CATBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier

    LIGHTGBM_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None  # type: ignore[assignment]
    LIGHTGBM_AVAILABLE = False

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False


def get_model(model_name: str, seed: int = 42):
    """Return a fixed baseline model without Optuna tuning."""
    if model_name == "lightgbm":
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm is not installed")
        return LGBMClassifier(
            objective="binary",
            n_estimators=1200,
            learning_rate=0.025,
            num_leaves=64,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )

    if model_name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is not installed")
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            n_estimators=1000,
            learning_rate=0.025,
            max_depth=5,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=2.0,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )

    if model_name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=600,
            max_depth=None,
            min_samples_leaf=3,
            min_samples_split=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )

    if model_name == "logistic":
        return LogisticRegression(
            C=0.5,
            max_iter=10000,
            solver="saga",
            penalty="l2",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model name: {model_name}")


def get_model_list() -> list[str]:
    """Return model names that can be trained in the current environment."""
    model_list: list[str] = []
    if CATBOOST_AVAILABLE:
        model_list.append("catboost")
    if LIGHTGBM_AVAILABLE:
        model_list.append("lightgbm")
    if XGBOOST_AVAILABLE:
        model_list.append("xgboost")
    model_list.extend(["extratrees", "logistic"])
    return model_list
