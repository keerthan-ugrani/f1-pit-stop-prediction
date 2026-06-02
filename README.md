# F1 Pit Stop Prediction

Production-style machine learning repository converted from the original Kaggle notebook `pitstopprediction.ipynb`.

The objective is to predict the probability that a Formula 1 driver will pit on the next lap. The target column is `PitNextLap`.

## Why this repository looks production-ready

This project separates the notebook logic into reusable modules:

```text
raw Kaggle CSVs
      ↓
schema validation
      ↓
standardized columns
      ↓
strategy-inspired feature engineering
      ↓
frequency encoding
      ↓
cross-validation
      ↓
base model training
      ↓
OOF prediction logging
      ↓
ensemble selection
      ↓
submission.csv
```

## Repository structure

```text
f1-pit-stop-prediction/
├── configs/
│   └── config.yaml
├── notebooks/
│   └── pitstopprediction.ipynb
├── scripts/
│   └── train.py
├── src/
│   └── f1_pit_stop_prediction/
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
├── tests/
│   └── test_features.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Models

The pipeline trains multiple model families when the packages are available:

- CatBoost
- LightGBM
- XGBoost
- ExtraTrees
- Logistic Regression

CatBoost is trained with native categorical handling. LightGBM, XGBoost, and ExtraTrees use ordinal encoding. Logistic Regression uses one-hot encoding and sparse-safe standard scaling.

## Ensemble methods

The repository keeps the ensemble logic from the notebook:

- single best model
- AUC-weighted probability blend
- rank average blend
- rank-remap blend
- confidence-gated blend
- logistic stacking

The final submission uses the candidate with the best out-of-fold ROC AUC.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

For a lighter local setup without CatBoost/LightGBM/XGBoost, install only the package core:

```bash
pip install -e .
```

The code will still run with the always-available models: ExtraTrees and Logistic Regression.

## Expected data

Place the Kaggle competition files in a folder such as `data/raw/`:

```text
data/raw/
├── train.csv
├── test.csv
└── sample_submission.csv
```

The expected training columns are:

```text
id, Driver, Compound, Race, Year, PitStop, LapNumber, Stint, TyreLife,
Position, LapTime (s), LapTime_Delta, Cumulative_Degradation,
RaceProgress, Position_Change, PitNextLap
```

## Run locally

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --cv-strategy stratified
```

To run only faster baseline models:

```bash
python scripts/train.py \
  --input-dir data/raw \
  --output-dir artifacts \
  --models extratrees logistic
```

## Run on Kaggle

Upload this repository as a Kaggle dataset or copy the files into a Kaggle notebook, then run:

```bash
python scripts/train.py \
  --input-dir /kaggle/input \
  --output-dir /kaggle/working/artifacts
```

The final file will be created at:

```text
/kaggle/working/artifacts/submission.csv
```

## Generated artifacts

After training, the pipeline writes:

```text
artifacts/
├── submission.csv
├── model_oof_scores.csv
├── candidate_ensemble_scores.csv
├── oof_predictions.csv
├── test_predictions_by_model.csv
├── oof_prediction_correlation.csv
└── experiment_summary.json
```

## Tests

```bash
pytest
```

## Portfolio framing

This is not just a Kaggle notebook. It demonstrates:

- data-contract validation
- feature-store style feature creation
- reproducible cross-validation
- modular model training
- out-of-fold validation discipline
- ensemble selection
- artifact logging
- CLI-based execution

That makes it suitable for a GitHub portfolio targeting Data Engineer, Data Scientist, ML Engineer, or AI Engineer roles.
