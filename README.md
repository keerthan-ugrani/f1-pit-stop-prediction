# F1 Pit Stop Prediction — Production-Style ML & Data Engineering Repository

This repository is a production-style conversion of the original Kaggle notebook `pitstopprediction.ipynb`.

The project predicts whether a Formula 1 driver is likely to pit on the next lap. In the dataset, the target column is:

```text
PitNextLap
```

This is a binary classification problem:

```text
1 = driver will pit on the next lap
0 = driver will not pit on the next lap
```

The goal of this repository is not only to get a strong Kaggle score, but also to show how a notebook-based machine learning experiment can be converted into a clean, maintainable, reproducible, and interview-ready ML/data engineering project.

---

## Table of contents

1. [Why this project matters](#why-this-project-matters)
2. [What this repository demonstrates](#what-this-repository-demonstrates)
3. [Project architecture](#project-architecture)
4. [Repository structure](#repository-structure)
5. [Where to look first](#where-to-look-first)
6. [Data overview](#data-overview)
7. [Example input data](#example-input-data)
8. [End-to-end pipeline flow](#end-to-end-pipeline-flow)
9. [Setup](#setup)
10. [How to run the project](#how-to-run-the-project)
11. [Tutorial: step-by-step walkthrough](#tutorial-step-by-step-walkthrough)
12. [Generated artifacts](#generated-artifacts)
13. [Models used](#models-used)
14. [Ensemble methods used](#ensemble-methods-used)
15. [Data engineering and production-level standards used](#data-engineering-and-production-level-standards-used)
16. [How to explain this project in an interview](#how-to-explain-this-project-in-an-interview)
17. [Future production improvements](#future-production-improvements)
18. [Common errors and fixes](#common-errors-and-fixes)

---

## Why this project matters

A Formula 1 pit stop is a high-impact strategic decision. Pitting too early can waste tyre performance. Pitting too late can lose lap time because of tyre degradation. Teams normally use telemetry, tyre age, lap progression, position, compound type, degradation patterns, and race context to decide whether a driver should pit.

This project converts that race-strategy problem into a machine learning classification pipeline.

Instead of simply asking, "Can we train a model?", this repository asks a more production-relevant question:

> Can we build a repeatable ML pipeline that ingests structured race data, validates the schema, engineers strategy-inspired features, trains multiple model families, evaluates them with cross-validation, blends predictions, and produces a clean submission artifact?

That is why this project is useful for a GitHub portfolio. It shows not only modelling knowledge, but also data engineering, production ML structure, and software engineering discipline.

---

## What this repository demonstrates

This repository demonstrates the following skills:

### Machine learning

- Binary classification
- Cross-validation
- Out-of-fold prediction strategy
- ROC AUC evaluation
- Tree-based models
- Linear baseline model
- Categorical feature handling
- Model ensembling
- Logistic stacking

### Data engineering

- Structured data ingestion
- Recursive file discovery
- Data contract validation
- Schema checks before training
- Standardized column naming
- Feature table generation
- Configurable input and output paths
- Artifact generation
- Data-quality reporting

### Production ML engineering

- Modular `src/` package layout
- CLI-based training entry point
- Configuration object using dataclasses
- Reproducible random seed handling
- Separation of notebook and production code
- Unit tests for feature engineering
- Packaging with `pyproject.toml`
- Environment dependencies in `requirements.txt`
- Generated model diagnostics and experiment summary

---

## Project architecture

```text
Kaggle CSV files
(train.csv, test.csv, sample_submission.csv)
        |
        v
Data loading and schema validation
src/f1_pit_stop_prediction/data.py
        |
        v
Column standardization
LapTime (s) -> LapTime_s
        |
        v
Feature engineering
src/f1_pit_stop_prediction/features.py
        |
        v
Preprocessing by model family
src/f1_pit_stop_prediction/preprocessing.py
        |
        v
Cross-validation split generation
src/f1_pit_stop_prediction/cv.py
        |
        v
Base model training
CatBoost, LightGBM, XGBoost, ExtraTrees, Logistic Regression
        |
        v
Out-of-fold prediction logging
        |
        v
Ensemble and stacking
src/f1_pit_stop_prediction/ensemble.py
        |
        v
Artifact generation
submission.csv, model scores, OOF predictions, experiment summary
```

The production entry point is:

```text
scripts/train.py
```

The orchestration layer is:

```text
src/f1_pit_stop_prediction/pipeline.py
```

---

## Repository structure

```text
f1-pit-stop-prediction/
|
├── configs/
│   └── config.yaml
|
├── notebooks/
│   └── pitstopprediction.ipynb
|
├── scripts/
│   └── train.py
|
├── src/
│   └── f1_pit_stop_prediction/
│       ├── __init__.py
│       ├── config.py
│       ├── cv.py
│       ├── data.py
│       ├── ensemble.py
│       ├── features.py
│       ├── models.py
│       ├── pipeline.py
│       ├── preprocessing.py
│       ├── train.py
│       └── utils.py
|
├── tests/
│   └── test_features.py
|
├── artifacts/
│   └── .gitkeep
|
├── CONVERSION_NOTES.md
├── Makefile
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Where to look first

| File | Why it matters |
|---|---|
| `README.md` | Full project explanation and tutorial. |
| `notebooks/pitstopprediction.ipynb` | Original Kaggle notebook kept for traceability. |
| `scripts/train.py` | Command-line entry point used to run the full pipeline. |
| `src/f1_pit_stop_prediction/pipeline.py` | Main orchestration layer. It connects loading, validation, features, training, ensembling, and artifact writing. |
| `src/f1_pit_stop_prediction/data.py` | Data ingestion, schema validation, and data-quality reporting. |
| `src/f1_pit_stop_prediction/features.py` | Strategy-inspired feature engineering. |
| `src/f1_pit_stop_prediction/preprocessing.py` | Model-specific preprocessing logic. |
| `src/f1_pit_stop_prediction/models.py` | Model factory for CatBoost, LightGBM, XGBoost, ExtraTrees, and Logistic Regression. |
| `src/f1_pit_stop_prediction/train.py` | Fold-based training logic and OOF prediction generation. |
| `src/f1_pit_stop_prediction/ensemble.py` | Weighted blending, rank averaging, confidence-gated blending, rank-remap blending, and stacking. |
| `tests/test_features.py` | Unit tests for feature engineering. |
| `configs/config.yaml` | Reference configuration for paths, seed, target, and CV settings. |

For a recruiter or hiring manager, the most important files to inspect are:

```text
pipeline.py
features.py
data.py
train.py
ensemble.py
README.md
```

These files show the difference between a simple notebook and a production-style ML project.

---

## Data overview

The project expects Kaggle-style CSV files:

```text
data/raw/
├── train.csv
├── test.csv
└── sample_submission.csv
```

### Required training columns

```text
id
Driver
Compound
Race
Year
PitStop
LapNumber
Stint
TyreLife
Position
LapTime (s)
LapTime_Delta
Cumulative_Degradation
RaceProgress
Position_Change
PitNextLap
```

### Required test columns

```text
id
Driver
Compound
Race
Year
PitStop
LapNumber
Stint
TyreLife
Position
LapTime (s)
LapTime_Delta
Cumulative_Degradation
RaceProgress
Position_Change
```

The test file must not contain `PitNextLap` because that is the value the model predicts.

### Target column

| Column | Meaning |
|---|---|
| `PitNextLap` | Binary target. `1` means the driver pits on the next lap; `0` means the driver does not pit on the next lap. |

### Feature columns

| Column | Meaning |
|---|---|
| `id` | Unique row identifier. |
| `Driver` | Driver identifier or abbreviation. |
| `Compound` | Tyre compound, for example soft, medium, or hard. |
| `Race` | Race or Grand Prix name. |
| `Year` | Season year. |
| `PitStop` | Whether a pit stop happened on the current lap. |
| `LapNumber` | Current lap number. |
| `Stint` | Current stint number. |
| `TyreLife` | Number of laps completed on the current tyre set. |
| `Position` | Driver position at the current lap. |
| `LapTime (s)` | Lap time in seconds. This is standardized internally to `LapTime_s`. |
| `LapTime_Delta` | Lap time difference or delta. |
| `Cumulative_Degradation` | Accumulated tyre/lap performance degradation signal. |
| `RaceProgress` | Fractional race progress, usually between 0 and 1. |
| `Position_Change` | Change in driver position. |

---

## Example input data

The real data should come from the Kaggle competition files. The example below is only to understand the schema.

### Example `train.csv`

```csv
id,Driver,Compound,Race,Year,PitStop,LapNumber,Stint,TyreLife,Position,LapTime (s),LapTime_Delta,Cumulative_Degradation,RaceProgress,Position_Change,PitNextLap
1,VER,SOFT,Bahrain,2024,0,10,1,10,1,90.12,0.10,0.22,0.25,0,0
2,HAM,MEDIUM,Bahrain,2024,0,18,1,18,5,91.45,0.35,0.57,0.45,-1,1
3,LEC,HARD,Bahrain,2024,1,19,2,1,3,92.10,0.05,0.08,0.48,1,0
```

### Example `test.csv`

```csv
id,Driver,Compound,Race,Year,PitStop,LapNumber,Stint,TyreLife,Position,LapTime (s),LapTime_Delta,Cumulative_Degradation,RaceProgress,Position_Change
101,VER,MEDIUM,Bahrain,2024,0,22,2,4,2,90.55,0.14,0.20,0.55,0
102,HAM,HARD,Bahrain,2024,0,35,2,17,6,92.20,0.45,0.71,0.80,1
```

### Example `sample_submission.csv`

```csv
id,PitNextLap
101,0.5
102,0.5
```

Important: the small example above is for understanding the format only. It is too small for real cross-validation training. For actual training, use the Kaggle dataset.

---

## End-to-end pipeline flow

The full pipeline is executed by:

```bash
python scripts/train.py --input-dir data/raw --output-dir artifacts
```

Internally, this calls:

```python
run_training_pipeline(config=config, model_list=args.models)
```

The pipeline performs the following steps:

```text
1. Set random seeds
2. Create output directory
3. Locate train.csv, test.csv, and sample_submission.csv
4. Load CSV files
5. Validate data schema
6. Rename raw columns into internal names
7. Build strategy-inspired features
8. Add frequency encodings for categorical variables
9. Split feature matrix and target vector
10. Create cross-validation splits
11. Train base models fold by fold
12. Generate out-of-fold predictions
13. Generate test predictions per model
14. Score models using OOF ROC AUC
15. Build ensemble candidates
16. Select best candidate by OOF AUC
17. Write submission.csv
18. Write experiment summary and diagnostic artifacts
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/f1-pit-stop-prediction.git
cd f1-pit-stop-prediction
```

### 2. Create a virtual environment

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

Full installation:

```bash
pip install -r requirements.txt
```

Editable package installation:

```bash
pip install -e .
```

Editable installation with optional model libraries:

```bash
pip install -e ".[models,dev]"
```

The optional heavy model libraries are:

```text
catboost
lightgbm
xgboost
```

If these libraries are not available, the pipeline can still run with:

```text
ExtraTrees
Logistic Regression
```

---

## How to run the project

### Option 1: Full training run

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts
```

### Option 2: Fast baseline run

This is useful when testing the repository locally.

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --models extratrees logistic
```

### Option 3: Race-grouped cross-validation

Use this if you want validation folds grouped by race.

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --cv-strategy group_race
```

If there are not enough unique races for the requested number of folds, the code safely falls back to stratified cross-validation.

### Option 4: Change number of folds and seed

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --n-splits 5 \
  --seed 42
```

### Option 5: Run on Kaggle

On Kaggle, the input path is usually under `/kaggle/input` and the writable output path is `/kaggle/working`.

```bash
python scripts/train.py \
  --input-dir /kaggle/input \
  --output-dir /kaggle/working/artifacts
```

The final Kaggle submission file will be:

```text
/kaggle/working/artifacts/submission.csv
```

---

## Tutorial: step-by-step walkthrough

This section explains how the project works from a data engineering and ML engineering point of view.

---

### Step 1: Configuration

Configuration is defined in:

```text
src/f1_pit_stop_prediction/config.py
```

The main object is:

```python
@dataclass(frozen=True)
class PipelineConfig:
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
```

Why this is production-style:

- Important constants are not hardcoded throughout the codebase.
- The target column is controlled centrally.
- The random seed is controlled centrally.
- Input and output paths are configurable.
- The CV strategy is configurable.

Example usage:

```python
from pathlib import Path
from f1_pit_stop_prediction.config import PipelineConfig

config = PipelineConfig(
    input_dir=Path("data/raw"),
    output_dir=Path("artifacts"),
    n_splits=5,
    seed=42,
    cv_strategy="stratified",
)
```

---

### Step 2: Data loading

Data loading is handled in:

```text
src/f1_pit_stop_prediction/data.py
```

The function:

```python
load_kaggle_data(config)
```

finds these files recursively inside the input directory:

```text
train.csv
test.csv
sample_submission.csv
```

This means the pipeline works even if Kaggle places files inside nested folders.

Example:

```python
from f1_pit_stop_prediction.config import PipelineConfig
from f1_pit_stop_prediction.data import load_kaggle_data

config = PipelineConfig(input_dir="data/raw")
bundle = load_kaggle_data(config)

print(bundle.train.shape)
print(bundle.test.shape)
print(bundle.sample_submission.shape)
```

Why this is production-style:

- Input discovery is handled by reusable code.
- The pipeline does not depend on notebook cell order.
- Data loading returns a structured `DatasetBundle` instead of loose variables.

---

### Step 3: Schema validation

Schema validation is handled by:

```python
validate_schema(train_df, test_df, sample_df, config)
```

This checks:

- All required training columns exist.
- All required test columns exist.
- The target column is not accidentally present in `test.csv`.
- The submission file has both `id` and `PitNextLap`.
- IDs are not duplicated.
- The target is binary.

Example:

```python
from f1_pit_stop_prediction.data import validate_schema

validate_schema(
    train_df=bundle.train,
    test_df=bundle.test,
    sample_df=bundle.sample_submission,
    config=config,
)
```

Why this matters:

In a notebook, data issues are often discovered late during model training. In a production pipeline, schema issues should fail early with clear error messages.

This project uses a simple but effective data contract.

---

### Step 4: Column standardization

The original dataset contains this column:

```text
LapTime (s)
```

This is readable for humans but inconvenient in Python code because of the space and parentheses. The pipeline renames it internally to:

```text
LapTime_s
```

The rename mapping is defined in `PipelineConfig`:

```python
column_rename_map = {"LapTime (s)": "LapTime_s"}
```

The standardization happens in:

```python
standardize_columns(train_df, test_df, config)
```

Why this is production-style:

- Raw data naming is preserved at the boundary.
- Internal code uses clean feature names.
- The transformation is centralized and traceable.

---

### Step 5: Feature engineering

Feature engineering is handled in:

```text
src/f1_pit_stop_prediction/features.py
```

The main function is:

```python
add_strategy_features(df)
```

It creates race-strategy-inspired features such as:

```text
Degradation_per_TyreLife
TyreLife_x_Degradation
TyreLife_x_RaceProgress
LapDelta_per_TyreLife
LapDelta_x_TyreLife
LapDelta_x_RaceProgress
LapTime_x_Degradation
Lap_x_RaceProgress
EarlyRace
MidRace
LateRace
TyreLife_per_Stint
Stint_x_RaceProgress
IsFirstStint
HasPittedBefore
Position_x_TyreLife
Position_x_Degradation
Position_x_RaceProgress
Top3Flag
Top10Flag
BackMarkerFlag
PositionLossFlag
PositionGainFlag
AbsPositionChange
JustPittedCurrentLap
Driver_Compound
Race_Compound
Driver_Race
Race_Year
Driver_Stint
Compound_Stint
```

Example:

```python
from f1_pit_stop_prediction.features import add_strategy_features

train_features = add_strategy_features(train_df)
print(train_features.columns)
```

Why these features help:

- Pit stop behaviour depends strongly on tyre life.
- Degradation interacts with tyre age.
- Race phase matters because early-race and late-race strategies differ.
- Stint number indicates whether the driver has already pitted.
- Track position affects strategy risk.
- Driver-compound and race-compound interactions capture context-specific patterns.

Why this is production-style:

- Feature logic is reusable.
- Feature logic is testable.
- Feature logic is separated from training code.
- Features are created without using the target, reducing leakage risk.

---

### Step 6: Frequency encoding

Categorical columns are also converted into frequency-based numeric signals.

The function is:

```python
add_frequency_encoding(train_df, test_df, categorical_cols)
```

Example:

```python
from f1_pit_stop_prediction.features import add_frequency_encoding

train_fe, test_fe = add_frequency_encoding(
    train_df=train_fe,
    test_df=test_fe,
    categorical_cols=["Driver", "Compound", "Race"],
)
```

If `Driver = VER` appears very often, then `Driver_freq` stores how common that driver is in the combined train/test feature space.

Why this is useful:

- Some models benefit from numeric representations of category prevalence.
- Frequency encoding gives a compact signal without creating too many one-hot columns.
- It is especially useful for high-cardinality categorical features.

Production note:

The current implementation fits the frequency map on combined train and test categories. This is common in Kaggle tabular workflows because test labels are not used. In a strict production environment, the frequency map should be fitted only on training data and persisted as a preprocessing artifact to avoid using future-serving distribution information.

---

### Step 7: Feature table creation

The full feature-building step is wrapped in:

```python
build_feature_tables(train_df, test_df, config)
```

It returns:

```python
train_fe, test_fe, features, categorical_cols, numeric_cols
```

Example:

```python
from f1_pit_stop_prediction.features import build_feature_tables

train_fe, test_fe, features, categorical_cols, numeric_cols = build_feature_tables(
    train_df=train_df,
    test_df=test_df,
    config=config,
)

print("Number of features:", len(features))
print("Categorical columns:", categorical_cols)
print("Numeric columns:", len(numeric_cols))
```

Why this is production-style:

- The pipeline explicitly tracks feature names.
- Numeric and categorical columns are separated for preprocessing.
- The output is easy to debug and log.

---

### Step 8: Preprocessing

Preprocessing is handled in:

```text
src/f1_pit_stop_prediction/preprocessing.py
```

Different model families need different preprocessing.

#### Tree models

For tree models like LightGBM, XGBoost, and ExtraTrees, the repository uses:

```python
build_tree_preprocessor(numeric_cols, categorical_cols)
```

This applies:

```text
Numeric columns      -> median imputation
Categorical columns  -> most-frequent imputation + ordinal encoding
```

#### Logistic Regression

For Logistic Regression, the repository uses:

```python
build_logistic_preprocessor(numeric_cols, categorical_cols)
```

This applies:

```text
Numeric columns      -> median imputation
Categorical columns  -> most-frequent imputation + one-hot encoding
All features         -> sparse-safe standard scaling
```

The scaler uses:

```python
StandardScaler(with_mean=False)
```

This is important because one-hot encoded matrices are sparse. Centering a sparse matrix would make it dense and memory-heavy.

#### CatBoost

CatBoost can handle categorical features natively. For CatBoost, categorical columns are converted to strings using:

```python
prepare_catboost_frame(df, categorical_cols)
```

Why this is production-style:

- Preprocessing is model-specific.
- Preprocessing is wrapped in scikit-learn-compatible transformers and pipelines.
- Missing-value handling is explicit.
- Unknown categories are handled safely.

---

### Step 9: Cross-validation

Cross-validation is handled in:

```text
src/f1_pit_stop_prediction/cv.py
```

The main function is:

```python
make_cv_splits(x, y, train_source_df, config)
```

Supported strategies:

```text
stratified
```

and

```text
group_race
```

#### Stratified cross-validation

Stratified CV keeps the target distribution similar across folds.

This is useful when the positive class is rare. Pit stops are usually much less frequent than non-pit laps, so stratification is important.

#### Grouped race cross-validation

Grouped CV can keep the same race from appearing in both train and validation folds.

This is useful when you want to test generalization across races instead of randomly mixing laps from the same race.

Example:

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --cv-strategy group_race
```

Why this is production-style:

- Validation strategy is explicit.
- The project supports both standard Kaggle-style validation and stricter group-based validation.
- Splits are generated once and reused consistently across models and stackers.

---

### Step 10: Model training

Model training is handled in:

```text
src/f1_pit_stop_prediction/train.py
```

The function:

```python
train_all_models(...)
```

trains each model fold by fold.

For each fold:

```text
1. Split train and validation rows
2. Fit preprocessing on the training fold only
3. Train the model
4. Predict validation fold
5. Predict test set
6. Store validation predictions in OOF array
7. Average test predictions across folds
8. Calculate fold AUC
```

This avoids a common Kaggle mistake: training preprocessing on the full dataset before validation.

The code uses scikit-learn `Pipeline` objects for encoded models:

```python
model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", get_model(model_name, config.seed + fold)),
    ]
)
```

Why this is production-style:

- Preprocessing and model are bundled together.
- Fold-specific preprocessing avoids validation leakage.
- OOF predictions provide honest validation estimates.
- Test predictions are averaged across folds for stability.

---

### Step 11: Out-of-fold predictions

Out-of-fold predictions are one of the most important parts of this repository.

For each training row, the model prediction is generated only from a model that did not train on that row.

This gives a more realistic estimate of model performance.

The repository writes:

```text
artifacts/oof_predictions.csv
```

This file is useful for:

- model comparison
- ensemble building
- error analysis
- stacking
- debugging overconfident models

Why this is production-style:

- Model selection is based on validation predictions, not leaderboard guessing.
- Stacking uses OOF predictions instead of in-sample predictions.
- OOF artifacts make experiments auditable.

---

### Step 12: Ensembling

Ensembling is handled in:

```text
src/f1_pit_stop_prediction/ensemble.py
```

The repository creates multiple ensemble candidates:

```text
single best model
AUC-weighted probability blend
rank average blend
rank-remap blend
confidence-gated blend
logistic stacking
```

Each ensemble candidate is scored using OOF ROC AUC.

The best candidate is selected automatically and used to create:

```text
artifacts/submission.csv
```

Why this is production-style:

- The final model is selected using validation evidence.
- Multiple ensemble strategies are compared in a repeatable way.
- The ensemble scores are written to disk.

---

### Step 13: Artifact generation

The pipeline writes results to the output directory.

Default:

```text
artifacts/
```

Generated files include:

```text
submission.csv
model_oof_scores.csv
candidate_ensemble_scores.csv
oof_predictions.csv
test_predictions_by_model.csv
oof_prediction_correlation.csv
experiment_summary.json
```

These files make the experiment reproducible and reviewable.

---

## Generated artifacts

### `submission.csv`

Final Kaggle submission file.

```csv
id,PitNextLap
101,0.12345
102,0.87123
```

### `model_oof_scores.csv`

Shows each base model and its OOF AUC.

Example:

```csv
model,oof_auc
catboost,0.9561
lightgbm,0.9548
xgboost,0.9532
extratrees,0.9487
logistic,0.9124
```

### `candidate_ensemble_scores.csv`

Shows every ensemble candidate and its OOF AUC.

Example:

```csv
candidate,oof_auc
rank_remap_blend,0.9580
weighted_probability_blend,0.9574
single_catboost,0.9561
logistic_stacking,0.9559
```

### `oof_predictions.csv`

Contains OOF predictions for each model, plus the true target.

Useful for:

- comparing model behaviour
- plotting prediction distributions
- checking misclassified examples
- training stackers

### `test_predictions_by_model.csv`

Contains test predictions from each base model.

Useful for:

- checking disagreement between models
- debugging ensemble behaviour
- manually testing blends

### `oof_prediction_correlation.csv`

Shows correlation between model OOF predictions.

Why this matters:

- Highly correlated models usually add less ensemble value.
- Less correlated but strong models can improve blending.

### `experiment_summary.json`

Contains a structured summary of the run:

```json
{
    "seed": 42,
    "n_splits": 5,
    "cv_strategy": "stratified",
    "features_count": 52,
    "models_trained": ["catboost", "lightgbm", "xgboost", "extratrees", "logistic"],
    "best_candidate": "rank_remap_blend",
    "best_oof_auc": 0.958,
    "data_quality": {
        "train": {},
        "test": {}
    }
}
```

The exact values depend on the dataset and models available in your environment.

---

## Models used

The model factory is defined in:

```text
src/f1_pit_stop_prediction/models.py
```

### CatBoost

CatBoost is useful because it handles categorical variables natively.

Used for:

- mixed numeric/categorical tabular data
- strong non-linear modelling
- categorical interactions

### LightGBM

LightGBM is a fast gradient boosting library for tabular data.

Used for:

- high-performance tabular classification
- fast training
- strong baseline performance

### XGBoost

XGBoost is another robust gradient boosting library.

Used for:

- strong non-linear modelling
- regularized tree boosting
- diversity against LightGBM and CatBoost

### ExtraTrees

ExtraTrees is a randomized tree ensemble.

Used for:

- fast baseline
- robust non-linear modelling
- model diversity

### Logistic Regression

Logistic Regression is a linear baseline.

Used for:

- sanity checking
- comparison against complex models
- stacking
- interpretable baseline behaviour

Why multiple models are useful:

Different model families make different errors. Ensembling benefits when models are individually strong but not perfectly correlated.

---

## Ensemble methods used

The ensemble logic is implemented in:

```text
src/f1_pit_stop_prediction/ensemble.py
```

### 1. Single best model

The simplest candidate is the best individual model based on OOF AUC.

### 2. AUC-weighted probability blend

Models with better OOF AUC receive higher weights.

The repository converts model AUC scores into softmax-style weights:

```python
weights = auc_to_weights(model_auc_scores, temperature=100)
```

### 3. Rank average blend

Instead of averaging raw probabilities, predictions are converted to ranks and then averaged.

This can help when different models produce probabilities on different scales.

### 4. Rank-remap blend

This method uses a strong anchor model and slightly adjusts its ordering using supporting models.

The goal is to keep the anchor model's probability distribution while improving ranking.

### 5. Confidence-gated blend

This blend modifies predictions mainly where the anchor model is uncertain.

For example, if the anchor prediction is very close to 0 or 1, it is trusted more. If it is in the uncertain middle region, supporting models are allowed to influence the result.

### 6. Logistic stacking

A Logistic Regression model is trained on OOF predictions from base models.

This is done in a cross-validated way to reduce overfitting.

---

## Data engineering and production-level standards used

This section is important for interviews. It explains what makes the project more than a Kaggle notebook.

---

### 1. Notebook-to-package conversion

Original Kaggle notebooks are useful for experimentation, but production projects need reusable code.

This repository moves logic into:

```text
src/f1_pit_stop_prediction/
```

Why this matters:

- Code can be imported and tested.
- Training can be run from the command line.
- Modules have clear responsibilities.
- The project can be extended without editing notebook cells.

---

### 2. `src/` layout

The repository uses a standard Python package structure:

```text
src/f1_pit_stop_prediction/
```

This is a common industry pattern because it avoids accidental imports from the project root and encourages clean packaging.

---

### 3. CLI entry point

The main executable script is:

```text
scripts/train.py
```

Example:

```bash
python scripts/train.py --input-dir data/raw --output-dir artifacts
```

Why this matters:

- The pipeline can run outside a notebook.
- It can be called by CI/CD tools.
- It can be scheduled by Airflow, Prefect, Dagster, or cron.
- It can run locally, on Kaggle, or in a cloud VM.

---

### 4. Data contract validation

The function:

```python
validate_schema(...)
```

checks whether the expected columns exist and whether the target is valid.

Why this matters:

Production pipelines should fail early when the input data is wrong.

Without schema validation, a model may fail much later with unclear errors or, worse, train on incorrect data.

---

### 5. Data-quality reporting

The function:

```python
data_quality_report(df, target_col=None)
```

logs information such as:

```text
shape
missing values
dtype counts
categorical cardinality
target distribution
```

This is written into:

```text
experiment_summary.json
```

Why this matters:

In production ML, data quality is often more important than the model itself. A simple data-quality report helps detect:

- missing values
- unexpected categorical cardinality
- target imbalance
- schema drift
- input data changes

---

### 6. Reproducibility

The project uses a fixed seed through:

```python
seed_everything(config.seed)
```

It sets:

```text
Python random seed
NumPy random seed
PYTHONHASHSEED
```

Why this matters:

Experiments should be repeatable. If a model improves, you should be able to reproduce that improvement later.

---

### 7. Config-driven execution

The project uses:

```text
PipelineConfig
configs/config.yaml
CLI arguments
```

This separates runtime settings from modelling logic.

Why this matters:

You can change paths, folds, seed, and CV strategy without rewriting source code.

---

### 8. Clear separation of responsibilities

Each module has a specific responsibility:

| Module | Responsibility |
|---|---|
| `config.py` | Configuration and constants. |
| `data.py` | Loading, validation, quality report. |
| `features.py` | Feature engineering. |
| `preprocessing.py` | Model-specific preprocessing. |
| `cv.py` | Cross-validation split creation. |
| `models.py` | Model factory. |
| `train.py` | Fold training and OOF prediction generation. |
| `ensemble.py` | Blending and stacking. |
| `pipeline.py` | End-to-end orchestration. |
| `utils.py` | Shared utilities. |

Why this matters:

In production teams, different people may work on data ingestion, feature engineering, modelling, validation, and deployment. Clear module boundaries make collaboration easier.

---

### 9. Cross-validation discipline

The repository trains models using folds and generates OOF predictions.

This is better than training once and trusting a random validation split.

Why this matters:

- Reduces dependence on one lucky split.
- Gives more reliable performance estimates.
- Enables stacking without target leakage.
- Makes model comparison more trustworthy.

---

### 10. Leakage-aware preprocessing

For encoded models, preprocessing is inside the fold-level scikit-learn pipeline:

```python
Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ]
)
```

Why this matters:

The imputer, encoder, and scaler are fitted only on the training fold, not on the validation fold.

This prevents validation leakage.

---

### 11. Model-family-specific preprocessing

The project does not force one preprocessing strategy for all models.

Instead:

```text
CatBoost             -> native categorical handling
LightGBM/XGBoost     -> ordinal encoding
ExtraTrees           -> ordinal encoding
Logistic Regression  -> one-hot encoding + scaling
```

Why this matters:

Different algorithms have different assumptions. A production-quality pipeline should respect those differences.

---

### 12. Optional dependency handling

The code checks whether CatBoost, LightGBM, and XGBoost are installed.

If they are not installed, the repository can still train available models.

Why this matters:

This improves portability across environments:

- local laptop
- Kaggle notebook
- CI environment
- cloud training instance

---

### 13. Artifact logging

The pipeline writes multiple artifacts instead of only printing a score.

Artifacts include:

```text
submission.csv
model_oof_scores.csv
candidate_ensemble_scores.csv
oof_predictions.csv
test_predictions_by_model.csv
oof_prediction_correlation.csv
experiment_summary.json
```

Why this matters:

Production ML workflows need traceability. You should know:

- which models were trained
- which candidate won
- what the validation score was
- how many features were used
- what the data quality looked like
- which seed and CV strategy were used

---

### 14. Unit tests

The repository includes:

```text
tests/test_features.py
```

Run tests with:

```bash
pytest
```

The current tests check whether feature engineering and frequency encoding produce expected columns.

Why this matters:

Feature engineering bugs can silently damage model performance. Even simple tests help protect the pipeline when code changes.

---

### 15. Packaging with `pyproject.toml`

The project includes:

```text
pyproject.toml
```

This allows the repository to be installed as a Python package:

```bash
pip install -e .
```

Why this matters:

This is closer to how real Python ML projects are structured. The code is not just a collection of scripts.

---

### 16. Makefile for common commands

The repository includes:

```text
Makefile
```

Available commands:

```bash
make install
make test
make train
```

Why this matters:

A Makefile gives developers a simple interface for common actions.

---

### 17. Raw data is not committed

The `.gitignore` should exclude local data and generated outputs.

This is important because Kaggle datasets can be large and may have licensing restrictions.

Recommended project convention:

```text
data/raw/          # local input data, not committed
artifacts/         # generated outputs, usually not committed except .gitkeep
```

Why this matters:

In production projects, code and data are usually versioned separately. Large datasets belong in object storage, DVC, Lakehouse storage, or a data warehouse, not directly inside Git.

---

### 18. Traceability from notebook to production code

The original notebook is kept under:

```text
notebooks/pitstopprediction.ipynb
```

Why this matters:

This shows the full evolution:

```text
experimentation notebook -> modular production-style pipeline
```

That is a strong portfolio signal because many real teams start with notebooks and later need to productionize them.

---

## How to explain this project in an interview

Here is a concise explanation:

> I converted a Kaggle F1 pit-stop prediction notebook into a production-style ML repository. The project predicts whether a driver will pit on the next lap using lap, tyre, race progress, degradation, position, compound, and driver context. I separated the workflow into proper modules for ingestion, schema validation, feature engineering, preprocessing, cross-validation, model training, ensembling, and artifact logging. The pipeline can be run from the command line, produces OOF predictions and submission artifacts, and includes unit tests and packaging files. It demonstrates not only modelling, but also data engineering and production ML practices.

For a Data Engineer role, emphasize:

```text
schema validation
data-quality report
modular pipeline
configurable paths
artifact generation
separation of raw data and generated outputs
reproducible execution
```

For a Data Scientist role, emphasize:

```text
feature engineering
cross-validation
OOF predictions
model comparison
ROC AUC
ensembling
stacking
```

For an ML Engineer role, emphasize:

```text
src package layout
CLI training
scikit-learn pipelines
optional dependency handling
unit tests
pyproject.toml
reproducible training
experiment artifacts
```

---

## Future production improvements

The current repository is production-style, but it is not yet a fully deployed production system. The following additions would make it even closer to industry MLOps standards.

### 1. Docker

Add a `Dockerfile` so the training environment is reproducible across machines.

Example future command:

```bash
docker build -t f1-pit-stop-prediction .
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/artifacts:/app/artifacts f1-pit-stop-prediction
```

### 2. GitHub Actions CI

Add CI to automatically run tests on every push.

Example future workflow:

```text
.github/workflows/ci.yml
```

Possible CI checks:

```text
install dependencies
run pytest
run linting
check formatting
```

### 3. MLflow experiment tracking

Use MLflow to log:

```text
parameters
metrics
artifacts
model versions
```

### 4. DVC or LakeFS for data versioning

Use data versioning to track which dataset version produced which model score.

### 5. Model registry

Register the best model artifact and promote it through stages:

```text
Staging -> Production -> Archived
```

### 6. Batch inference script

Add a separate script:

```text
scripts/predict.py
```

This would load a trained model and score new race-lap data.

### 7. API serving

Expose predictions through a FastAPI service:

```text
POST /predict
```

### 8. Monitoring

Track prediction drift and feature drift after deployment.

Example metrics:

```text
input schema drift
categorical cardinality drift
missing-value drift
prediction distribution drift
model performance drift
```

### 9. Feature store

Move reusable race-strategy features into a feature store or shared transformation layer.

### 10. Orchestration

Schedule the training or inference pipeline with:

```text
Airflow
Prefect
Dagster
```

---

## Common errors and fixes

### Error: `FileNotFoundError: Could not find train.csv`

Cause:

The input directory does not contain the required Kaggle files.

Fix:

```bash
mkdir -p data/raw
```

Place these files inside `data/raw/`:

```text
train.csv
test.csv
sample_submission.csv
```

Then run:

```bash
python scripts/train.py --input-dir data/raw --output-dir artifacts
```

---

### Error: `Missing columns in train.csv`

Cause:

The training file does not match the expected schema.

Fix:

Check whether the column names match exactly, especially:

```text
LapTime (s)
PitNextLap
```

---

### Error: `Target column PitNextLap should not be present in test.csv`

Cause:

The test file contains the target column.

Fix:

Remove `PitNextLap` from `test.csv`.

---

### Error: CatBoost, LightGBM, or XGBoost not installed

Cause:

Some model libraries are optional and may not be installed in your environment.

Fix:

Install full requirements:

```bash
pip install -r requirements.txt
```

Or run only baseline models:

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --models extratrees logistic
```

---

### Error: GitHub repository not found while pushing

Cause:

The remote repository URL is incorrect or the repository does not exist.

Fix:

Create the repository on GitHub first, then run:

```bash
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/f1-pit-stop-prediction.git
git branch -M main
git push -u origin main
```

---

## Final portfolio positioning

This repository should be presented as:

```text
A production-style tabular ML pipeline for Formula 1 pit-stop prediction, converted from a Kaggle notebook into a modular Python package with data validation, feature engineering, cross-validation, ensemble modelling, artifact logging, unit tests, and command-line execution.
```

This makes the project relevant for:

```text
Data Engineer
Data Analyst
Data Scientist
Machine Learning Engineer
AI Engineer
MLOps Engineer
```

The strongest message is:

> I did not just build a model. I converted an experimental notebook into a reproducible ML pipeline that follows software engineering and data engineering practices.
