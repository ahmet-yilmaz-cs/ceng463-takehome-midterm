"""Leakage-safe preprocessing for the Adult data.

Every transformation (imputation, scaling, encoding) is a step inside a
scikit-learn ``ColumnTransformer``. When it is placed in a ``Pipeline`` with a
model, ``fit`` learns its statistics (medians, means, standard deviations,
category lists) from the training data only; inside cross-validation this is
the training part of each fold.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ceng463.data import (
    ADULT_CATEGORICAL, ADULT_NUMERIC, ADULT_POSITIVE_LABEL, ADULT_TARGET,
)

# Decisions from the Q1a audit: fnlwgt is a census sampling weight and
# education duplicates education_num one-to-one.
ADULT_DROPPED = ["fnlwgt", "education"]
ADULT_NUM_FEATURES = [c for c in ADULT_NUMERIC if c not in ADULT_DROPPED]
ADULT_CAT_FEATURES = [c for c in ADULT_CATEGORICAL if c not in ADULT_DROPPED]
ADULT_FEATURES = ADULT_NUM_FEATURES + ADULT_CAT_FEATURES

MISSING_CATEGORY = "Missing"


def adult_X_y(df):
    """Return the model inputs ``X`` and the 0/1 target ``y`` (1 = ">50K")."""
    X = df[ADULT_FEATURES]
    y = (df[ADULT_TARGET] == ADULT_POSITIVE_LABEL).astype(int)
    return X, y


def make_adult_preprocessor(scale=True, categorical_missing="category"):
    """Build the preprocessing step for the Adult features.

    Parameters
    ----------
    scale : bool
        Standardise numeric features (needed for distance- and
        gradient-based models such as k-NN and logistic regression; not
        needed for tree-based models).
    categorical_missing : {"category", "most_frequent"}
        "category" fills missing categorical values with an explicit
        "Missing" category, so the model can use the fact that a value was
        missing. "most_frequent" fills them with the most common training
        category.

    Unknown categories at prediction time (values never seen in the training
    data) are encoded as all zeros instead of raising an error.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    if categorical_missing == "category":
        cat_imputer = SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)
    elif categorical_missing == "most_frequent":
        cat_imputer = SimpleImputer(strategy="most_frequent")
    else:
        raise ValueError(f"unknown categorical_missing: {categorical_missing!r}")

    categorical_steps = [
        ("impute", cat_imputer),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), ADULT_NUM_FEATURES),
        ("cat", Pipeline(categorical_steps), ADULT_CAT_FEATURES),
    ])
