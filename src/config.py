"""Shared paths and constants for the churn project notebooks."""

from pathlib import Path


# Project directories
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


# Data files
RAW_CSV = DATA_DIR / "raw" / "telco_churn.csv"
CLEAN_CSV = DATA_DIR / "clean_dataset.csv"
SPLITS_CSV = DATA_DIR / "splits.csv"
FEATURE_CSV = DATA_DIR / "feature_dataset.csv"
SEGMENTS_CSV = DATA_DIR / "customer_segments.csv"


# Model configuration
RANDOM_STATE = 42
N_FOLDS = 5