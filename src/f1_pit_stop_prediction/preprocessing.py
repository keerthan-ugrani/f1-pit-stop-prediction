"""Preprocessing builders for different model families."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def build_tree_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Preprocess features for tree models using ordinal-encoded categoricals."""
    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_cols), ("cat", categorical_transformer, categorical_cols)],
        remainder="drop",
    )


def _make_one_hot_encoder() -> OneHotEncoder:
    """Create a OneHotEncoder compatible with recent and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_logistic_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    """Preprocess features for Logistic Regression with one-hot encoding and scaling."""
    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_cols), ("cat", categorical_transformer, categorical_cols)],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return Pipeline(
        steps=[
            ("column_transformer", column_transformer),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )


def prepare_catboost_frame(df: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    """Convert categorical columns to strings for CatBoost."""
    df = df.copy()
    for col in categorical_cols:
        df[col] = df[col].fillna("__MISSING__").astype(str)
    return df
