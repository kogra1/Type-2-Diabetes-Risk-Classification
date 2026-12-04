import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, precision_score,
                             recall_score)

from src.config import CLASS_NAMES


def describe_predictions(name, y_true, y_pred):
    """Returns the accuracy, confusion matrix and classification report as text."""
    return (f"{name}\n{'-' * len(name)}\n"
            f"Accuracy: {accuracy_score(y_true, y_pred):.4f}\n"
            f"Confusion matrix (rows = actual, columns = predicted: {', '.join(CLASS_NAMES)}):\n"
            f"{confusion_matrix(y_true, y_pred)}\n"
            f"{classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)}")


def validation_scores(model, X_train, y_train, X_validation, y_validation):
    """Returns the scores for one row of the comparison table."""
    y_pred = model.predict(X_validation)
    return {
        "Train Accuracy": accuracy_score(y_train, model.predict(X_train)),
        "Validation Accuracy": accuracy_score(y_validation, y_pred),
        "Precision": precision_score(y_validation, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_validation, y_pred, average="macro", zero_division=0),
        "F1-Score": f1_score(y_validation, y_pred, average="macro", zero_division=0),
    }


def bootstrap_f1(y_true, y_pred, n_boot=1000, seed=0):
    """
    95% bootstrap interval of the macro F1 (resamples the rows of the held-out set).
    Returns (low, high).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def heldout_table(models, X, y):
    """
    Scores already trained pipelines on a held-out set: {name: fitted pipeline}.
    Returns a table with accuracy, macro F1 (with its bootstrap interval) and the recall of the two risk classes.
    """
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X)
        low, high = bootstrap_f1(y, y_pred)
        recall = recall_score(y, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y, y_pred),
            "F1-Score": f1_score(y, y_pred, average="macro", zero_division=0),
            "F1 low (95%)": low,
            "F1 high (95%)": high,
            "Recall Prediabetes": recall[1],
            "Recall Diabetes": recall[2],
        })
    return pd.DataFrame(rows).set_index("Model").round(4)
