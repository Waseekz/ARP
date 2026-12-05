"""Classification metrics used throughout the project.

WA (weighted accuracy) = overall accuracy; UA (unweighted accuracy) = mean per-class
recall. This follows the usual IEMOCAP naming convention.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def classification_metrics(y_true, y_pred, num_classes: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(num_classes), where=support > 0)
    return {
        "wa": float((y_true == y_pred).mean()),
        "ua": float(recall[support > 0].mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class_recall": recall.tolist(),
        "confusion": cm.tolist(),
        "n": int(len(y_true)),
    }
