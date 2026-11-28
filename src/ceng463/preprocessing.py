"""Leakage-safe preprocessing for the Adult data.

Every transformation (imputation, scaling, encoding, binning) is a step inside
a scikit-learn ``ColumnTransformer``. When it is placed in a ``Pipeline`` with
a model, ``fit`` learns its statistics (medians, means, standard deviations,
category lists, bin edges) from the training data only; inside
cross-validation this is the training part of each fold.
"""

import numpy as np
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler,
)

from ceng463.data import (
    ADULT_CATEGORICAL, ADULT_NUMERIC, ADULT_POSITIVE_LABEL, ADULT_TARGET,
    AMES_ID_COLUMNS, AMES_TARGET,
)

# Decisions from the Q1a audit: fnlwgt is a census sampling weight and
# education duplicates education_num one-to-one.
ADULT_DROPPED = ["fnlwgt", "education"]
ADULT_NUM_FEATURES = [c for c in ADULT_NUMERIC if c not in ADULT_DROPPED]
ADULT_CAT_FEATURES = [c for c in ADULT_CATEGORICAL if c not in ADULT_DROPPED]
ADULT_FEATURES = ADULT_NUM_FEATURES + ADULT_CAT_FEATURES

# Zero-inflated, heavily right-skewed numeric features (Q1a audit).
ADULT_SKEWED = ["capital_gain", "capital_loss"]

MISSING_CATEGORY = "Missing"


def adult_X_y(df):
    """Return the model inputs ``X`` and the 0/1 target ``y`` (1 = ">50K")."""
    X = df[ADULT_FEATURES]
    y = (df[ADULT_TARGET] == ADULT_POSITIVE_LABEL).astype(int)
    return X, y


def _categorical_imputer(categorical_missing):
    if categorical_missing == "category":
        return SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)
    if categorical_missing == "most_frequent":
        return SimpleImputer(strategy="most_frequent")
    raise ValueError(f"unknown categorical_missing: {categorical_missing!r}")


def make_adult_preprocessor(scale=True, categorical_missing="category", log_skewed=False):
    """Build the one-hot preprocessing step for the Adult features.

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
    log_skewed : bool
        Apply ``log(1 + x)`` to ``capital_gain`` and ``capital_loss`` before
        scaling.

    Unknown categories at prediction time (values never seen in the training
    data) are encoded as all zeros instead of raising an error.
    """
    def numeric_pipeline(log):
        steps = [("impute", SimpleImputer(strategy="median"))]
        if log:
            steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    categorical_steps = Pipeline([
        ("impute", _categorical_imputer(categorical_missing)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    if log_skewed:
        plain = [c for c in ADULT_NUM_FEATURES if c not in ADULT_SKEWED]
        numeric_parts = [
            ("num", numeric_pipeline(log=False), plain),
            ("skewed", numeric_pipeline(log=True), ADULT_SKEWED),
        ]
    else:
        numeric_parts = [("num", numeric_pipeline(log=False), ADULT_NUM_FEATURES)]

    return ColumnTransformer(numeric_parts + [("cat", categorical_steps, ADULT_CAT_FEATURES)])


NUMERIC_TREATMENTS = {
    "none": dict(scale=False, log_skewed=False),
    "standard": dict(scale=True, log_skewed=False),
    "log_standard": dict(scale=True, log_skewed=True),
}


class AdultPreprocessor(TransformerMixin, BaseEstimator):
    """``make_adult_preprocessor`` as an estimator whose options are tunable.

    Wrapping the builder lets a grid search treat the numeric treatment as an
    ordinary hyperparameter (``pre__numeric``), e.g. for k-NN.

    Parameters
    ----------
    numeric : {"none", "standard", "log_standard"}
        No scaling; standardisation; or log(1 + x) on the skewed features
        followed by standardisation.
    categorical_missing : {"category", "most_frequent"}
        See ``make_adult_preprocessor``.
    """

    def __init__(self, numeric="standard", categorical_missing="category"):
        self.numeric = numeric
        self.categorical_missing = categorical_missing

    def fit(self, X, y=None):
        if self.numeric not in NUMERIC_TREATMENTS:
            raise ValueError(f"unknown numeric treatment: {self.numeric!r}")
        self.transformer_ = make_adult_preprocessor(
            categorical_missing=self.categorical_missing, **NUMERIC_TREATMENTS[self.numeric],
        ).fit(X, y)
        return self

    def transform(self, X):
        return self.transformer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.transformer_.get_feature_names_out()


def _shift_by_one(X):
    """Move all codes up by one so that code 0 is free for unseen categories."""
    return X + 1


def make_adult_binned_preprocessor(n_bins=10):
    """Fully categorical representation for Categorical Naive Bayes.

    - Numeric features (age, education_num, hours_per_week): median
      imputation, then quantile binning into at most ``n_bins`` bins. Bin
      edges are learned from the training data; bins that would contain only
      repeated values are merged by scikit-learn (e.g. education_num has only
      16 distinct values).
    - Skewed features (capital_gain, capital_loss): more than 90% zeros, so
      quantile bins would collapse into a single bin and lose the signal.
      They are binned into ``n_bins`` equal-width bins on the log(1 + x)
      scale instead, which keeps zero in its own bin.
    - ``n_bins=None``: no binning. Every distinct numeric value seen in the
      training data becomes its own category (the finest possible
      representation); values not seen in training are treated like unseen
      categories below.
    - Categorical features: missing -> "Missing" category, then integer codes.
    - All codes are shifted by one. Categories never seen in training are
      encoded as -1 and therefore become code 0, a category with zero training
      count whose probability comes only from the smoothing parameter.

    Use ``AdultBinnedPreprocessor`` to tune ``n_bins`` in a grid search.
    """
    plain = [c for c in ADULT_NUM_FEATURES if c not in ADULT_SKEWED]

    def unseen_as_minus_one():
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    if n_bins is None:
        numeric_parts = [
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("ordinal", unseen_as_minus_one()),
            ]), ADULT_NUM_FEATURES),
        ]
    else:
        numeric_parts = [
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                         quantile_method="averaged_inverted_cdf", subsample=None)),
            ]), plain),
            ("skewed", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="uniform")),
            ]), ADULT_SKEWED),
        ]
    encode = ColumnTransformer(numeric_parts + [
        ("cat", Pipeline([
            ("impute", _categorical_imputer("category")),
            ("ordinal", unseen_as_minus_one()),
        ]), ADULT_CAT_FEATURES),
    ])
    return Pipeline([
        ("encode", encode),
        ("shift", FunctionTransformer(_shift_by_one, feature_names_out="one-to-one")),
    ])


class AdultBinnedPreprocessor(TransformerMixin, BaseEstimator):
    """``make_adult_binned_preprocessor`` with ``n_bins`` as a tunable parameter.

    ``n_bins=None`` means no binning (each distinct numeric value is a category).
    """

    def __init__(self, n_bins=10):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        self.transformer_ = make_adult_binned_preprocessor(self.n_bins).fit(X, y)
        return self

    def transform(self, X):
        return self.transformer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.transformer_.get_feature_names_out()


# --------------------------------------------------------------------------
# Ames Housing (Q3)
# --------------------------------------------------------------------------

# MS SubClass is stored as a number but is a nominal dwelling-type code
# (DataDocumentation.txt), so it is treated as categorical.
AMES_NOMINAL_CODES = ["MS SubClass"]


def ames_feature_lists(df):
    """Return (numeric, categorical) feature names; IDs and the target are excluded."""
    features = [c for c in df.columns if c not in AMES_ID_COLUMNS + [AMES_TARGET]]
    numeric = [c for c in features
               if is_numeric_dtype(df[c]) and c not in AMES_NOMINAL_CODES]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def ames_X_y(df, numeric, categorical):
    """Model inputs and the sale price in dollars."""
    X = df[numeric + categorical].copy()
    X[AMES_NOMINAL_CODES] = X[AMES_NOMINAL_CODES].astype(str)
    return X, df[AMES_TARGET]


def make_ames_preprocessor(numeric, categorical, scale=True):
    """Median imputation (+ missing indicators) and optional scaling for numeric
    features; "Missing" category and one-hot encoding (unknown categories ->
    all zeros) for categorical features. Fitted on training data only."""
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline([
            ("impute", _categorical_imputer("category")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
