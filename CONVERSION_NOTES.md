# Conversion Notes

The original Kaggle notebook was converted into a modular repository without changing the core ML approach.

## Notebook sections mapped to modules

- Environment/configuration → `config.py`, `utils.py`
- Ingestion/schema checks → `data.py`
- Feature engineering/frequency encoding → `features.py`
- Cross-validation → `cv.py`
- Preprocessing → `preprocessing.py`
- Model factory → `models.py`
- OOF training → `train.py`
- Blending/stacking → `ensemble.py`
- End-to-end execution → `pipeline.py`
- CLI execution → `scripts/train.py`

## Main production improvements

- Removed notebook-only `display()` calls from runtime code.
- Added a CLI entry point.
- Added schema validation before training.
- Added artifact logging to a configurable output directory.
- Added unit tests for feature engineering.
- Kept the original notebook under `notebooks/` for traceability.
