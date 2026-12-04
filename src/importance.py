import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_validate
from sklearn.svm import SVC

from src.config import SEED
from src.preprocessing import make_smote


def importance_table(trained, X_validation, y_validation, feature_names):
    """Permutation importance of every feature for every model."""
    tables = []
    for smote, models in trained.items():
        for name, model in models.items():
            # permutation importance handled here
            result = permutation_importance(model, X_validation, y_validation, scoring="f1_macro",
                                            n_repeats=10, random_state=SEED, n_jobs=-1)
            tables.append(pd.DataFrame({"Model": name, "SMOTE": smote, "Feature": feature_names,
                                        "Permutation Importance": result.importances_mean,
                                        "Std PermImport": result.importances_std}))

    # Sort by model name, and by importance within each model
    return pd.concat(tables).sort_values(["Model", "SMOTE", "Permutation Importance"],
                                         ascending=[True, True, False], ignore_index=True)


def importance_text(table):
    """Same table as text, one block per model so it's easier to read."""
    return "\n\n".join(
        f"Feature importance: {name} (SMOTE: {smote})\n"
        + group[["Feature", "Permutation Importance", "Std PermImport"]].round(4).to_string(index=False)
        for (name, smote), group in table.groupby(["Model", "SMOTE"]))


def compare_feature_subset(X_train, y_train, feature_names, top_features, cv):
    """Compares a model using all the features to one using only the top ones."""
    # replace with the (untrained) model you want to test
    drop_name = "SVM (linear, C=0.1)"
    drop_model = SVC(kernel="linear", C=0.1, random_state=SEED)

    models = {"No": drop_model, "Yes": Pipeline([("smote", make_smote()), ("model", drop_model)])}
    top_columns = [i for i, feature in enumerate(feature_names) if feature in set(top_features)]
    subsets = {f"all {len(feature_names)}": slice(None), f"top {len(top_columns)}": top_columns}

    rows = []
    for smote, model in models.items():
        for features, columns in subsets.items():
            scores = cross_validate(model, X_train[:, columns], y_train, cv=cv, scoring=["accuracy", "f1_macro"],
                                    n_jobs=-1)
            rows.append({"Model": drop_name, "SMOTE": smote, "Features": features,
                         "CV Accuracy": scores["test_accuracy"].mean(), "CV F1-Score": scores["test_f1_macro"].mean()})
    return pd.DataFrame(rows).set_index(["Model", "SMOTE", "Features"]).round(4)
