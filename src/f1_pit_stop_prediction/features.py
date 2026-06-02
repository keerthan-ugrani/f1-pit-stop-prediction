"""Feature engineering for pit-stop prediction."""

from __future__ import annotations

import pandas as pd

from .config import PipelineConfig


def add_strategy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create race-strategy-inspired features without using the target."""
    df = df.copy()

    # Tyre and degradation features
    df["Degradation_per_TyreLife"] = df["Cumulative_Degradation"] / (df["TyreLife"].abs() + 1)
    df["TyreLife_x_Degradation"] = df["TyreLife"] * df["Cumulative_Degradation"]
    df["TyreLife_x_RaceProgress"] = df["TyreLife"] * df["RaceProgress"]
    df["TyreLife_squared"] = df["TyreLife"] ** 2

    # Lap time features
    df["LapDelta_per_TyreLife"] = df["LapTime_Delta"] / (df["TyreLife"].abs() + 1)
    df["LapDelta_x_TyreLife"] = df["LapTime_Delta"] * df["TyreLife"]
    df["LapDelta_x_RaceProgress"] = df["LapTime_Delta"] * df["RaceProgress"]
    df["LapTime_x_Degradation"] = df["LapTime_s"] * df["Cumulative_Degradation"]

    # Race phase features
    df["Lap_x_RaceProgress"] = df["LapNumber"] * df["RaceProgress"]
    df["EarlyRace"] = (df["RaceProgress"] <= 0.33).astype("int8")
    df["MidRace"] = ((df["RaceProgress"] > 0.33) & (df["RaceProgress"] <= 0.75)).astype("int8")
    df["LateRace"] = (df["RaceProgress"] > 0.75).astype("int8")

    # Stint features
    df["TyreLife_per_Stint"] = df["TyreLife"] / (df["Stint"].abs() + 1)
    df["Stint_x_RaceProgress"] = df["Stint"] * df["RaceProgress"]
    df["IsFirstStint"] = (df["Stint"] == 1).astype("int8")
    df["HasPittedBefore"] = (df["Stint"] > 1).astype("int8")

    # Position features
    df["Position_x_TyreLife"] = df["Position"] * df["TyreLife"]
    df["Position_x_Degradation"] = df["Position"] * df["Cumulative_Degradation"]
    df["Position_x_RaceProgress"] = df["Position"] * df["RaceProgress"]
    df["Top3Flag"] = (df["Position"] <= 3).astype("int8")
    df["Top10Flag"] = (df["Position"] <= 10).astype("int8")
    df["BackMarkerFlag"] = (df["Position"] > 15).astype("int8")
    df["PositionLossFlag"] = (df["Position_Change"] > 0).astype("int8")
    df["PositionGainFlag"] = (df["Position_Change"] < 0).astype("int8")
    df["AbsPositionChange"] = df["Position_Change"].abs()

    # Current-lap pit feature
    df["JustPittedCurrentLap"] = (df["PitStop"] == 1).astype("int8")

    # Categorical interactions
    df["Driver_Compound"] = df["Driver"].astype(str) + "_" + df["Compound"].astype(str)
    df["Race_Compound"] = df["Race"].astype(str) + "_" + df["Compound"].astype(str)
    df["Driver_Race"] = df["Driver"].astype(str) + "_" + df["Race"].astype(str)
    df["Race_Year"] = df["Race"].astype(str) + "_" + df["Year"].astype(str)
    df["Driver_Stint"] = df["Driver"].astype(str) + "_" + df["Stint"].astype(str)
    df["Compound_Stint"] = df["Compound"].astype(str) + "_" + df["Stint"].astype(str)

    return df


def add_frequency_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add frequency encodings fitted on combined train and test categories."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    if not categorical_cols:
        return train_df, test_df

    combined = pd.concat([train_df[categorical_cols], test_df[categorical_cols]], axis=0, ignore_index=True)

    for col in categorical_cols:
        freq_map = combined[col].astype(str).value_counts(normalize=True)
        train_df[f"{col}_freq"] = train_df[col].astype(str).map(freq_map).astype("float32")
        test_df[f"{col}_freq"] = test_df[col].astype(str).map(freq_map).astype("float32")

    return train_df, test_df


def build_feature_tables(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str]]:
    """Build final feature tables and feature name lists."""
    train_fe = add_strategy_features(train_df)
    test_fe = add_strategy_features(test_df)

    feature_cols_before_encoding = [
        col for col in train_fe.columns if col not in [config.id_col, config.target_col]
    ]
    categorical_cols_initial = train_fe[feature_cols_before_encoding].select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    train_fe, test_fe = add_frequency_encoding(train_fe, test_fe, categorical_cols_initial)

    features = [col for col in train_fe.columns if col not in [config.id_col, config.target_col]]
    categorical_cols = train_fe[features].select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = [col for col in features if col not in categorical_cols]

    return train_fe, test_fe, features, categorical_cols, numeric_cols


def create_matrices(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    features: list[str],
    config: PipelineConfig,
):
    """Create X, y, X_test, and test ID objects."""
    x = train_fe[features].copy()
    y = train_fe[config.target_col].astype(int).copy()
    x_test = test_fe[features].copy()
    test_ids = test_fe[config.id_col].copy()
    return x, y, x_test, test_ids
