"""Evaluation helpers shared by Q2, Q4 and Q5 (binary classification, 1 = ">50K").

All functions take true labels and predictions/scores that were produced on
data the model was not trained on (validation data or out-of-fold
predictions). They only compute numbers; nothing is written to disk.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

CLASS_NAMES = ("<=50K", ">50K")   # index 0 = negative class, 1 = positive class


def positive_scores(model, X):
    """Return a score for the positive class, or None if the model has none.

    Uses ``predict_proba`` when available, otherwise ``decision_function``.
    Both rank rows the same way for ROC-AUC and PR-AUC.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def summary_metrics(y_true, y_pred, y_score=None):
    """Accuracy, Macro-F1 and, if scores are given, ROC-AUC and PR-AUC.

    PR-AUC is the average precision of the positive class. A constant score
    (e.g. the majority-class dummy) gives ROC-AUC 0.5 and PR-AUC equal to the
    positive-class rate.
    """
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_score is not None:
        result["roc_auc"] = roc_auc_score(y_true, y_score)
        result["pr_auc"] = average_precision_score(y_true, y_score)
    return result


def per_class_table(y_true, y_pred):
    """Precision, recall, F1 and support for each class as a DataFrame."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0,
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(CLASS_NAMES, name="class"),
    )


def confusion_table(y_true, y_pred):
    """Confusion matrix with labelled rows (true class) and columns (predicted class)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=pd.Index([f"true {c}" for c in CLASS_NAMES]),
        columns=pd.Index([f"pred {c}" for c in CLASS_NAMES]),
    )


def evaluate(model, X, y):
    """Evaluate a fitted model on (X, y).

    Returns ``(summary, per_class, confusion)``: a dict of summary metrics,
    the per-class table and the confusion matrix.
    """
    y = np.asarray(y)
    y_pred = model.predict(X)
    y_score = positive_scores(model, X)
    return (
        summary_metrics(y, y_pred, y_score),
        per_class_table(y, y_pred),
        confusion_table(y, y_pred),
    )
