"""Q5 model-selection protocol, fixed before the Q5b-Q5e results are computed.

Everything that decides the final model is written down here and committed
before the robustness study, the bootstrap, the selection table and the test
evaluation are run: the use-case scenario, the criteria and how each one is
measured, the weights, the fixed interpretability / complexity scores, the
normalisation, the sensitivity analysis, the corruption scenario and the
bootstrap settings. The Q5 notebook only applies these rules.
"""

import numpy as np
import pandas as pd

from ceng463.config import SEED
from ceng463.preprocessing import ADULT_NUM_FEATURES, ADULT_SKEWED

# --------------------------------------------------------------------------
# Use case and weights (Q5d)
# --------------------------------------------------------------------------

SCENARIO = (
    "Public-sector screening: an agency uses the predicted income class to pre-screen "
    "applicants for a support programme. Decisions must be explainable to the applicant, "
    "and the inputs are self-reported survey answers that may contain errors."
)

# Weights sum to 1. Order: performance, robustness, interpretability, cost, complexity.
WEIGHTS = {
    "performance": 0.35,
    "robustness": 0.20,
    "interpretability": 0.25,
    "cost": 0.10,
    "complexity": 0.10,
}

# How each criterion is measured and whether larger raw values are better.
CRITERIA = {
    "performance": ("Q5a mean 5-fold CV Macro-F1 on the training part", True),
    "robustness": ("Q5b mean validation Macro-F1 over the three corrupted severities "
                   "divided by the clean validation Macro-F1", True),
    "interpretability": ("fixed score 1-5 (INTERPRETABILITY below)", True),
    "cost": ("log10 of (training time on the training part + prediction time on the "
             "validation part), seconds, one CPU core", False),
    "complexity": ("fixed implementation simplicity score 1-5, 5 = simplest "
                   "(COMPLEXITY below)", True),
}

# Fixed scores, assigned from the structure of each frozen model (not measured).
INTERPRETABILITY = {
    "Logistic Regression": (4, "one coefficient per (one-hot) feature, global and additive"),
    "Categorical NB": (4, "additive per-feature log-likelihood contributions (as in Q2e)"),
    "k-NN": (2, "only local explanations by similar training rows, no global model"),
    "Decision Tree": (3, "readable rules, but depth 15 gives many long paths"),
    "Random Forest": (2, "200 trees; explained only through importances"),
    "AdaBoost": (2, "weighted sum of 1600 stumps"),
    "Gradient Boosting": (1, "1600 depth-3 trees with feature interactions"),
}
COMPLEXITY = {
    "Logistic Regression": (5, "standard pipeline, two hyperparameters"),
    "Categorical NB": (3, "needs the custom binning / unseen-category preprocessor"),
    "k-NN": (4, "simple, but the whole training set must be stored and searched"),
    "Decision Tree": (4, "single standard model, four hyperparameters"),
    "Random Forest": (4, "standard ensemble, few settings"),
    "AdaBoost": (4, "standard ensemble, two settings"),
    "Gradient Boosting": (3, "interacting settings and the longest training"),
}

# --------------------------------------------------------------------------
# Selection rule (Q5d -> Q5e)
# --------------------------------------------------------------------------
# 1. Each criterion is min-max normalised over the candidates to [0, 1], with
#    1 = best (direction from CRITERIA); a criterion on which all candidates are
#    equal gets 0.5 for everyone.
# 2. Weighted sum with WEIGHTS; the candidate with the highest total is the
#    selected model. Ties are broken by higher performance.
# 3. Q5e evaluates all candidates once on the test part; the selected model is
#    the one chosen in step 2 (test results do not change the choice).

def normalise(raw):
    """Min-max normalise a candidates x criteria table to [0, 1] (1 = best)."""
    out = pd.DataFrame(index=raw.index)
    for criterion, (_, higher_is_better) in CRITERIA.items():
        col = raw[criterion].astype(float)
        span = col.max() - col.min()
        scaled = (col - col.min()) / span if span > 0 else pd.Series(0.5, index=col.index)
        out[criterion] = scaled if higher_is_better else 1 - scaled
    return out


def weighted_scores(normalised, weights=WEIGHTS):
    """Weighted sum of the normalised criteria for each candidate."""
    w = pd.Series(weights)
    return normalised[w.index].mul(w, axis=1).sum(axis=1)


def select(normalised, raw, weights=WEIGHTS):
    """Name of the selected candidate (highest weighted score, ties -> performance)."""
    scores = weighted_scores(normalised, weights)
    order = pd.DataFrame({"score": scores.round(12), "performance": raw["performance"]})
    return order.sort_values(["score", "performance"], ascending=False).index[0]

# --------------------------------------------------------------------------
# Sensitivity analysis (Q5d)
# --------------------------------------------------------------------------
# (a) One weight at a time: the weight is set to each value in SWEEP_VALUES and
#     the other four are rescaled proportionally so that all weights sum to 1.
# (b) Random weights: N_RANDOM_WEIGHTS weight vectors drawn uniformly from the
#     simplex (Dirichlet(1, ..., 1), seed SEED); share of draws each candidate wins.

SWEEP_VALUES = np.round(np.arange(0.0, 0.61, 0.05), 2)
N_RANDOM_WEIGHTS = 10_000


def sweep_weights(criterion, value, weights=WEIGHTS):
    """Weights with ``criterion`` set to ``value`` and the others rescaled to sum to 1."""
    others = {c: w for c, w in weights.items() if c != criterion}
    scale = (1 - value) / sum(others.values())
    return {criterion: value, **{c: w * scale for c, w in others.items()}}


def random_weights(n=N_RANDOM_WEIGHTS, seed=SEED):
    """``n`` weight vectors drawn uniformly from the simplex."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.dirichlet(np.ones(len(WEIGHTS)), size=n), columns=list(WEIGHTS))

# --------------------------------------------------------------------------
# Robustness scenario (Q5b): misreported numeric answers
# --------------------------------------------------------------------------
# Gaussian noise is added to the numeric answers of the validation part with
# standard deviation = severity x the feature's standard deviation on the
# training part. The noisy values are rounded to integers (all Adult numeric
# features are integers) and clipped to the range seen in the training part.
# capital_gain / capital_loss: a zero means "no capital income" and is kept as
# reported; only the non-zero amounts are misreported (their standard deviation
# and range are taken from the non-zero training values, so they stay non-zero).
# One standard-normal noise matrix (seed SEED) is drawn once and scaled for each
# severity, so the severities differ only in size, and every model sees exactly
# the same corrupted rows. Categorical features are not changed.

NOISE_SEVERITIES = (0.0, 0.1, 0.25, 0.5)   # 0.0 = clean validation part


def corrupt_numeric(X_val, X_train, severity, seed=SEED):
    """Validation features with misreported numeric answers at the given severity."""
    X = X_val.copy()
    if severity == 0:
        return X
    noise = np.random.default_rng(seed).standard_normal((len(X), len(ADULT_NUM_FEATURES)))
    for j, col in enumerate(ADULT_NUM_FEATURES):
        train = X_train[col]
        if col in ADULT_SKEWED:
            train = train[train != 0]
            rows = X[col].to_numpy() != 0
        else:
            rows = np.ones(len(X), dtype=bool)
        values = X[col].to_numpy(dtype=float)
        noisy = values + severity * train.std() * noise[:, j]
        noisy = np.clip(np.round(noisy), train.min(), train.max())
        X[col] = np.where(rows, noisy, values).astype(X_val[col].dtype)
    return X

# --------------------------------------------------------------------------
# Paired bootstrap (Q5c)
# --------------------------------------------------------------------------
# Sampling unit: one validation row. B resamples of the validation rows with
# replacement; in each resample both models are scored on the same rows and
# the difference in Macro-F1 (model A - model B) is recorded. 95% percentile
# interval. Main pair: the two candidates with the highest Q5a CV Macro-F1
# (A = first, B = second). For context the same is reported for the first
# candidate against every other candidate.

BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE = 0.95
