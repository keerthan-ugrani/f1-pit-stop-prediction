.PHONY: install test train

install:
	pip install -r requirements.txt

test:
	pytest

train:
	python scripts/train.py --input-dir data/raw --output-dir artifacts
