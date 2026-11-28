"""Train/validation/test partitions.

The Adult split is created once in the Q1 notebook, saved to
data/splits/adult_split.csv and reused by every later question, so all models
are trained and evaluated on exactly the same rows.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ceng463.config import SEED, SPLITS_DIR
from ceng463.data import ADULT_CATEGORICAL, ADULT_NUMERIC, ADULT_TARGET, load_adult, load_ames

PARTS = ("train", "val", "test")
ADULT_SPLIT_FILE = SPLITS_DIR / "adult_split.csv"
AMES_SPLIT_FILE = SPLITS_DIR / "ames_split.csv"


def drop_exact_duplicates(df):
    """Drop repeated copies of rows that are identical in all features and the label.

    The first occurrence is kept. ``source_file`` is ignored in the comparison.
    """
    return df[~df.duplicated(subset=ADULT_NUMERIC + ADULT_CATEGORICAL + [ADULT_TARGET])]


def three_way_split(index, y, sizes=(0.6, 0.2, 0.2), stratify=True, seed=SEED):
    """Split ``index`` into train/val/test parts with the given size fractions.

    Done in two steps: first test is separated, then the remainder is split
    into train and validation. With ``stratify=True`` both steps preserve the
    class proportions of ``y``; ``y`` is only needed for stratification and
    may be ``None`` otherwise (e.g. for a continuous target).
    """
    train_size, val_size, test_size = sizes
    index = np.asarray(index)
    if y is None:
        if stratify:
            raise ValueError("stratify=True needs y")
        y = np.zeros(len(index))
    y = np.asarray(y)

    rest_idx, test_idx, rest_y, _ = train_test_split(
        index, y, test_size=test_size, random_state=seed,
        stratify=y if stratify else None,
    )
    train_idx, val_idx = train_test_split(
        rest_idx, test_size=val_size / (train_size + val_size), random_state=seed,
        stratify=rest_y if stratify else None,
    )
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def save_split(split, path=ADULT_SPLIT_FILE):
    """Save a split as a CSV with one row per data row: ``row_id,part``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.concat(
        [pd.DataFrame({"row_id": split[p], "part": p}) for p in PARTS]
    ).sort_values("row_id")
    table.to_csv(path, index=False)


def load_split(path=ADULT_SPLIT_FILE):
    """Load a saved split and return ``{part: sorted array of row ids}``."""
    table = pd.read_csv(path)
    return {p: np.sort(table.loc[table["part"] == p, "row_id"].to_numpy()) for p in PARTS}


def load_adult_parts(include_test=False):
    """Return ``{part: DataFrame}`` for the saved Adult split.

    The test part is left out unless ``include_test=True``. It must only be
    requested once, for the final evaluation in Q5e.
    """
    adult = load_adult()
    split = load_split()
    parts = PARTS if include_test else ("train", "val")
    return {p: adult.loc[split[p]] for p in parts}


def load_ames_parts(include_test=False):
    """Return ``{part: DataFrame}`` for the saved Ames split (test only if asked)."""
    ames = load_ames()
    split = load_split(AMES_SPLIT_FILE)
    parts = PARTS if include_test else ("train", "val")
    return {p: ames.loc[split[p]] for p in parts}
