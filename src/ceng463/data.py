"""Loaders for the raw Adult (classification) and Ames Housing (regression) data.

The loaders only parse the files and fix their encoding quirks. They do not
drop rows, impute values or split the data: those steps belong to the audit,
split and preprocessing stages so that every decision stays visible.
"""

import pandas as pd

from ceng463.config import ADULT_RAW_DIR, AMES_RAW_DIR

# --------------------------------------------------------------------------
# Adult (UCI)
# --------------------------------------------------------------------------

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]
ADULT_TARGET = "income"
ADULT_POSITIVE_LABEL = ">50K"
ADULT_NUMERIC = [
    "age", "fnlwgt", "education_num", "capital_gain", "capital_loss",
    "hours_per_week",
]
ADULT_CATEGORICAL = [
    "workclass", "education", "marital_status", "occupation", "relationship",
    "race", "sex", "native_country",
]


def _read_adult_file(path, skiprows):
    return pd.read_csv(
        path,
        header=None,
        names=ADULT_COLUMNS,
        skiprows=skiprows,
        skipinitialspace=True,  # values are separated by ", "
        na_values="?",          # missing values are encoded as "?"
    )


def load_adult():
    """Return the full Adult data (adult.data + adult.test) as one DataFrame.

    - "?" is parsed as a missing value.
    - The first line of adult.test ("|1x3 Cross validator") is skipped.
    - Labels in adult.test end with "." (">50K."); the dot is removed so both
      files share the same two labels.
    - A ``source_file`` column records which original file each row came
      from. It is for auditing only and must not be used as a feature.

    Rows are returned in file order with a fresh 0..n-1 index; duplicates are
    kept so the audit can report them.
    """
    train = _read_adult_file(ADULT_RAW_DIR / "adult.data", skiprows=0)
    test = _read_adult_file(ADULT_RAW_DIR / "adult.test", skiprows=1)
    train["source_file"] = "adult.data"
    test["source_file"] = "adult.test"

    df = pd.concat([train, test], ignore_index=True)
    df[ADULT_TARGET] = df[ADULT_TARGET].str.rstrip(".")
    return df


# --------------------------------------------------------------------------
# Ames Housing (De Cock, 2011)
# --------------------------------------------------------------------------

AMES_TARGET = "SalePrice"
AMES_ID_COLUMNS = ["Order", "PID"]

# In these columns the literal string "NA" is a real category meaning the
# house does not have the feature (e.g. "NA" in Pool QC = no pool), as stated
# in DataDocumentation.txt. It is not a missing value.
AMES_NA_MEANS_NONE = [
    "Alley", "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1",
    "BsmtFin Type 2", "Fireplace Qu", "Garage Type", "Garage Finish",
    "Garage Qual", "Garage Cond", "Pool QC", "Fence", "Misc Feature",
]


def load_ames():
    """Return the Ames Housing data (2930 houses, 82 columns).

    pandas treats the string "NA" as missing by default, which would turn
    "no pool" / "no garage" into fake missing values. Here only empty cells
    are parsed as missing, and "NA" in the columns listed in
    ``AMES_NA_MEANS_NONE`` is renamed to the explicit category "None".
    Genuinely missing values (empty cells) stay NaN.
    """
    df = pd.read_csv(
        AMES_RAW_DIR / "AmesHousing.txt",
        sep="\t",
        keep_default_na=False,
        na_values=[""],
        encoding="latin-1",
    )
    for col in AMES_NA_MEANS_NONE:
        df[col] = df[col].replace("NA", "None")
    return df
