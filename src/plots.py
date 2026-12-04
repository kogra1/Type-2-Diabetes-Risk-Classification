"""
The figures are saved in the folder "results/figures".
"""
import matplotlib

matplotlib.use("Agg")   # so plots don't pop up and pause the program

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, log_loss
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.neural_network import MLPClassifier

from src.config import CLASS_NAMES, FIGURES_DIR, SEED
from src.cross_validation import make_pipeline


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)
    print(f"  {name}", flush=True)


# FFNN: loss and accuracy per epoch
def plot_epochs(X_train, y_train, X_validation, y_validation, n_epochs=150):
    classes = np.unique(y_train)
    configs = {
        "FFNN (100)": dict(hidden_layer_sizes=(100,)),
        "FFNN (32, alpha=0.1)": dict(hidden_layer_sizes=(32,), alpha=0.1),
        "FFNN (64-32, alpha=0.1)": dict(hidden_layer_sizes=(64, 32), alpha=0.1),
    }
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, params in configs.items():
        nn = MLPClassifier(random_state=SEED, **params)
        train_loss, val_loss, train_acc, val_acc = [], [], [], []
        for _ in range(n_epochs):
            nn.partial_fit(X_train, y_train, classes=classes)
            train_loss.append(log_loss(y_train, nn.predict_proba(X_train), labels=classes))
            val_loss.append(log_loss(y_validation, nn.predict_proba(X_validation), labels=classes))
            train_acc.append(accuracy_score(y_train, nn.predict(X_train)))
            val_acc.append(accuracy_score(y_validation, nn.predict(X_validation)))
        line, = ax_loss.plot(train_loss, "--", label=f"{name} train")
        ax_loss.plot(val_loss, color=line.get_color(), label=f"{name} validation")
        line, = ax_acc.plot(train_acc, "--", label=f"{name} train")
        ax_acc.plot(val_acc, color=line.get_color(), label=f"{name} validation")
    ax_loss.set(title="Loss per epoch", xlabel="Epoch", ylabel="Log-loss")
    ax_acc.set(title="Accuracy per epoch", xlabel="Epoch", ylabel="Accuracy")
    for ax in (ax_loss, ax_acc):
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    save(fig, "1_ffnn_epochs.png")


# Learning curves
def plot_learning_curves(models, X, y, cv):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for ax, (name, model) in zip(axes.ravel(), models.items()):
        sizes, train, val = learning_curve(make_pipeline(model), X, y, cv=cv, scoring="f1_macro",
                                           train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1)
        ax.plot(sizes, train.mean(axis=1), marker="o", label="train")
        ax.plot(sizes, val.mean(axis=1), marker="o", label="validation")
        ax.set(title=name, xlabel="Training samples", ylabel="Macro F1")
        ax.legend()
        ax.grid(alpha=0.3)
    save(fig, "2_learning_curves.png")


# Validation curves
def plot_validation_curves(models, X, y, cv):
    random_forest = clone(models["Random Forest"]).set_params(n_estimators=200)
    # (title, model, parameter, values, log scale)
    specs = [
        ("KNN: k", models["KNN (k=25)"], "n_neighbors", [3, 5, 10, 15, 25, 40, 60], False),
        ("Decision Tree: max_depth", models["Decision Tree"], "max_depth", [2, 3, 5, 7, 10, 15], False),
        ("Random Forest: max_depth", random_forest, "max_depth", [2, 4, 6, 8, 12, 16], False),
        ("Logistic Regression: C", models["Logistic Regression"], "C", [0.001, 0.01, 0.1, 1, 10, 100], True),
        ("SVM (rbf): C", models["SVM (rbf)"], "C", [0.1, 0.3, 1, 3, 10, 30], True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, model, param, values, log) in zip(axes.ravel(), specs):
        train, val = validation_curve(make_pipeline(model), X, y, param_name=f"model__{param}",
                                      param_range=values, cv=cv, scoring="f1_macro", n_jobs=-1)
        ax.plot(values, train.mean(axis=1), marker="o", label="train")
        ax.plot(values, val.mean(axis=1), marker="o", label="validation")
        if log:
            ax.set_xscale("log")
        ax.set(title=title, xlabel=param, ylabel="Macro F1")
        ax.legend()
        ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    save(fig, "3_validation_curves.png")


# Barplot of the CV results
def plot_cv_table(table):
    table = table.sort_values("F1-Score")
    pos = np.arange(len(table))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 9), sharey=True)
    ax1.barh(pos, table["F1-Score"], xerr=table["F1 std"], capsize=3)
    ax1.set_yticks(pos)
    ax1.set_yticklabels(table.index, fontsize=8)
    ax1.set(title="Macro F1 (mean +- std over folds)", xlabel="Macro F1")
    ax2.barh(pos - 0.2, table["Train Accuracy"], 0.4, label="Train")
    ax2.barh(pos + 0.2, table["Validation Accuracy"], 0.4, label="Validation")
    ax2.set(title="Train vs validation accuracy", xlabel="Accuracy")
    ax2.legend()
    save(fig, "4_cv_barplot.png")


# Confusion matrices
def draw_confusion(ax, title, y_true, y_pred):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASS_NAMES, normalize="true",
                                            values_format=".2f", cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title)


def plot_cv_confusion(y_true, predictions):
    # out-of-fold predictions on the training set, one panel per family
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for ax, (name, y_pred) in zip(axes.ravel(), predictions.items()):
        draw_confusion(ax, name, y_true, y_pred)
    save(fig, "5a_confusion_cv.png")


def plot_test_confusion(name, y_true, y_pred):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    draw_confusion(ax, f"{name}: test set", y_true, y_pred)
    save(fig, "5b_confusion_test.png")
