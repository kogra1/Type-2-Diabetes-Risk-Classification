import pandas as pd

from src.evaluate import describe_predictions, validation_scores

TIE = 0.005   # smaller F1 gaps than this don't mean much


def compare_models(trained, training_sets, X_validation, y_validation):
    """
    Scores every model on the validation set.
    Returns the table and the full reports.
    """
    rows, reports = [], []
    for smote, models in trained.items():
        for name, model in models.items():
            rows.append({"Model": name, "SMOTE": smote,
                         **validation_scores(model, *training_sets[smote], X_validation, y_validation)})
            reports.append(describe_predictions(f"{name} (SMOTE: {smote})", y_validation, model.predict(X_validation)))

    # Comparison table of all models on the validation set
    table = pd.DataFrame(rows).set_index(["Model", "SMOTE"]).round(4)
    return table.sort_values("F1-Score", ascending=False, kind="stable"), "\n\n".join(reports)


def select_model(table):
    """Picks the model with the best macro F1. If it's basically a tie, picks the more accurate one."""
    tied = table[table["F1-Score"] >= table["F1-Score"].max() - TIE]
    return tied["Validation Accuracy"].idxmax()
