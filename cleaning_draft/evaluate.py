"""
Evaluation helpers: cross-validation table, evaluation on a held-out set, out-of-fold reports.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_predict, cross_validate

from models import CLASS_NAMES

# Precision, recall and F1 are macro averages (each of the 3 classes weighted equally)
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, average="macro", zero_division=0),
    "recall": make_scorer(recall_score, average="macro", zero_division=0),
    "f1": make_scorer(f1_score, average="macro", zero_division=0),
    "recall_prediabetes": make_scorer(recall_score, labels=[1], average="macro", zero_division=0),
    "recall_diabetes": make_scorer(recall_score, labels=[2], average="macro", zero_division=0),
}


def cv_table(pipelines, X, y, cv):
    """
    Cross-validates every pipeline on the same folds.
    pipelines: {name: pipeline}. Metrics are computed on each fold (mean over the folds; F1 std = std over the folds).
    Returns the comparison table, best macro F1 first.
    """
    rows = []
    for name, pipeline in pipelines.items():
        s = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=-1)
        rows.append({
            "Model": name,
            "Train Accuracy": s["train_accuracy"].mean(),
            "Validation Accuracy": s["test_accuracy"].mean(),
            "Gap": s["train_accuracy"].mean() - s["test_accuracy"].mean(),
            "Precision": s["test_precision"].mean(),
            "Recall": s["test_recall"].mean(),
            "F1-Score": s["test_f1"].mean(),
            "F1 std": s["test_f1"].std(ddof=0),
            "Recall Prediabetes": s["test_recall_prediabetes"].mean(),
            "Recall Diabetes": s["test_recall_diabetes"].mean(),
        })
        print(f"  {name}: macro F1 {rows[-1]['F1-Score']:.4f}", flush=True)
    return pd.DataFrame(rows).set_index("Model").round(4).sort_values("F1-Score", ascending=False)


def evaluate_model(model, X, y):
    """
    Evaluates a trained model on a held-out set.
    Returns the accuracy, confusion matrix, and classification report.
    """
    y_pred = model.predict(X)
    return (accuracy_score(y, y_pred), confusion_matrix(y, y_pred),
            classification_report(y, y_pred, target_names=CLASS_NAMES, zero_division=0))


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


def oof_report(pipeline, X, y, cv):
    """
    Confusion matrix and classification report of the out-of-fold predictions (one prediction per training row).
    """
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=-1)
    print(f"Confusion matrix (out-of-fold):\n{confusion_matrix(y, y_pred)}")
    print(classification_report(y, y_pred, target_names=CLASS_NAMES, zero_division=0))
