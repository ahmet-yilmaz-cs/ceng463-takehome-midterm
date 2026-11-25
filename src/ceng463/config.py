"""Project-wide constants: random seed, CV settings and file paths."""

from pathlib import Path

SEED = 42
CV_FOLDS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ADULT_RAW_DIR = RAW_DIR / "adult"
AMES_RAW_DIR = RAW_DIR / "ames"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
FROZEN_DIR = RESULTS_DIR / "frozen"
