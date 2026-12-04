import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.config import N_SPLITS, SEED
from src.preprocessing import make_preprocessor

# Precision, recall and F1 are macro averages (each of the 3 classes weighted equally)
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, average="macro", zero_division=0),
    "recall": make_scorer(recall_score, average="macro", zero_division=0),
    "f1": make_scorer(f1_score, average="macro", zero_division=0),
    "recall_prediabetes": make_scorer(recall_score, labels=[1], average="macro", zero_division=0),
    "recall_diabetes": make_scorer(recall_score, labels=[2], average="macro", zero_division=0),
}


def make_cv():
    """
    The stratified K-fold used everywhere (same folds for every model).
    """
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def make_pipeline(model):
    """
    Preprocessing + a copy of the model, so that the imputer and the scaler are fitted on the training part only.
    """
    return Pipeline([("preprocessor", make_preprocessor()), ("model", clone(model))])


def grid_search(grids, X, y, cv):
    """
    Grid search (macro F1, cross-validation) for every family of make_grids().
    Returns all the configurations tried.
    """
    results = []
    for family, (model, grid) in grids.items():
        search = GridSearchCV(make_pipeline(model), grid, scoring="f1_macro", cv=cv, n_jobs=-1,
                              return_train_score=True, refit=False)
        search.fit(X, y)
        print(f"  {family}: best {search.best_params_} (macro F1 {search.best_score_:.4f})", flush=True)
        found = pd.DataFrame(search.cv_results_)
        results.append(pd.DataFrame({"Family": family, "Parameters": found["params"].astype(str),
                                     "Train F1": found["mean_train_score"], "Validation F1": found["mean_test_score"],
                                     "F1 std": found["std_test_score"]}))
    return pd.concat(results).set_index("Family").round(4)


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
    return pd.DataFrame(rows).set_index("Model").round(4).sort_values("F1-Score", ascending=False)


def tied_with_best(table):
    """
    Models whose macro F1 is within one standard deviation of the best cannot be told apart reliably
    """
    best = table.iloc[0]
    return table.index[table["F1-Score"] >= best["F1-Score"] - best["F1 std"]].tolist()


def out_of_fold_predictions(pipelines, X, y, cv):
    """Predicts each training row using a model that wasn't trained on it."""
    return {name: cross_val_predict(pipeline, X, y, cv=cv, n_jobs=-1) for name, pipeline in pipelines.items()}
