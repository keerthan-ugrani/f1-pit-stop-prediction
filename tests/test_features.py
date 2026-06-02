"""Basic unit tests for feature engineering."""

from __future__ import annotations

import pandas as pd

from f1_pit_stop_prediction.features import add_strategy_features, add_frequency_encoding


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2],
            "Driver": ["VER", "HAM"],
            "Compound": ["SOFT", "MEDIUM"],
            "Race": ["Bahrain", "Bahrain"],
            "Year": [2024, 2024],
            "PitStop": [0, 1],
            "LapNumber": [10, 11],
            "Stint": [1, 2],
            "TyreLife": [10, 1],
            "Position": [1, 5],
            "LapTime_s": [90.0, 91.5],
            "LapTime_Delta": [0.1, 0.3],
            "Cumulative_Degradation": [0.2, 0.4],
            "RaceProgress": [0.25, 0.75],
            "Position_Change": [0, -1],
        }
    )


def test_strategy_features_are_added() -> None:
    df = add_strategy_features(_sample_frame())
    assert "Degradation_per_TyreLife" in df.columns
    assert "Driver_Compound" in df.columns
    assert df.loc[0, "Top3Flag"] == 1


def test_frequency_encoding_adds_columns() -> None:
    train_df = add_strategy_features(_sample_frame())
    test_df = add_strategy_features(_sample_frame())
    train_fe, test_fe = add_frequency_encoding(train_df, test_df, ["Driver", "Compound"])
    assert "Driver_freq" in train_fe.columns
    assert "Compound_freq" in test_fe.columns
