"""Configuration objects for the F1 pit-stop prediction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration for training and prediction."""

    id_col: str = "id"
    target_col: str = "PitNextLap"
    n_splits: int = 5
    seed: int = 42
    cv_strategy: Literal["stratified", "group_race"] = "stratified"
    group_col: str = "Race"
    clip_low: float = 1e-7
    clip_high: float = 1 - 1e-7
    input_dir: Path = Path("/kaggle/input")
    output_dir: Path = Path("artifacts")

    raw_features: list[str] = field(
        default_factory=lambda: [
            "id",
            "Driver",
            "Compound",
            "Race",
            "Year",
            "PitStop",
            "LapNumber",
            "Stint",
            "TyreLife",
            "Position",
            "LapTime (s)",
            "LapTime_Delta",
            "Cumulative_Degradation",
            "RaceProgress",
            "Position_Change",
        ]
    )

    column_rename_map: dict[str, str] = field(
        default_factory=lambda: {"LapTime (s)": "LapTime_s"}
    )

    @property
    def base_features(self) -> list[str]:
        return [
            "Driver",
            "Compound",
            "Race",
            "Year",
            "PitStop",
            "LapNumber",
            "Stint",
            "TyreLife",
            "Position",
            "LapTime_s",
            "LapTime_Delta",
            "Cumulative_Degradation",
            "RaceProgress",
            "Position_Change",
        ]
