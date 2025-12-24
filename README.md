# Brain Tumor Classification

A pipeline for binary classification of brain MRI images (healthy vs. tumorous) using a convolutional neural network.

## Repository layout
- `data/raw/` - raw images grouped by class (kept out of git)
- `data/processed/` - train/val/test splits created by `scripts/prepare_data.py`
- `models/` - saved model checkpoints (kept out of git)
- `scripts/` - data preparation, training, and evaluation scripts

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
- Source: https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection

## Classes
Class labels are derived from the folder names under `data/raw/`:
- `healthy`
- `tumorous`

## Reproducibility
- The data split uses a fixed seed (default `42`) and can be changed via `--seed`.
- Python dependencies are pinned in `requirements.txt` for consistent installs.

