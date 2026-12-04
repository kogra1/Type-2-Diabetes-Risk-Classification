"""
Runs the whole project: loads the data, trains the models and saves the results.
Run with: python main.py
"""
import os
import time
import warnings

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import CLASS_NAMES, EXTERNAL_CYCLE, FIGURES_DIR, RESULTS_DIR, TRAIN_CYCLE
from src.cross_validation import (cv_table, grid_search, make_cv, make_pipeline, out_of_fold_predictions,
                                  tied_with_best)
from src.evaluate import describe_predictions, heldout_table
from src.importance import compare_feature_subset, importance_table, importance_text
from src.load_data import check_overlap, load_nhanes, summary
from src.models import make_cv_models, make_family_models, make_grids, train_models
from src.plots import (plot_cv_confusion, plot_cv_table, plot_epochs, plot_learning_curves, plot_test_confusion,
                       plot_validation_curves)
from src.preprocessing import make_preprocessor, make_smote, split_80_20, split_xy
from src.selection import TIE, compare_models, select_model

# change number based on how many of the important features you want to use.
TOP_FEATURES = 25
TOP_MODELS = 6


def hide_svm_warning():
    """Hides the SVC(probability=True) warning, it was filling up the terminal."""
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.svm\._base")
    os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning:sklearn.svm._base"


def step(title):
    print(f"\n===== {title} =====", flush=True)


def save_table(table, name):
    table.to_csv(RESULTS_DIR / f"{name}.csv")


def save_text(text, name):
    (RESULTS_DIR / f"{name}.txt").write_text(text + "\n", encoding="utf-8")


def main():
    start = time.perf_counter()
    hide_svm_warning()
    pd.set_option("display.width", 220, "display.max_columns", None)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    step(f"1. Load the data (NHANES {TRAIN_CYCLE})")
    check_overlap([TRAIN_CYCLE, EXTERNAL_CYCLE])
    df = load_nhanes(TRAIN_CYCLE)
    summary(df, TRAIN_CYCLE)

    step("2. Split and preprocess")
    # 20% test, then 20% of what's left for validation
    X, y = split_xy(df)
    X_rest, X_test, y_rest, y_test = split_80_20(X, y)
    X_train, X_validation, y_train, y_validation = split_80_20(X_rest, y_rest)
    print(f"Training: {len(X_train)} rows, validation: {len(X_validation)}, test: {len(X_test)}")

    preprocessor = make_preprocessor().fit(X_train)
    feature_names = preprocessor.get_feature_names_out()
    X_train, X_validation = preprocessor.transform(X_train), preprocessor.transform(X_validation)

    # ===== Step 2.5: SMOTE =====
    # train everything with and without SMOTE
    training_sets = {"No": (X_train, y_train), "Yes": make_smote().fit_resample(X_train, y_train)}
    for smote, (_, labels) in training_sets.items():
        print(f"SMOTE: {smote:<3} -> {dict(zip(CLASS_NAMES, labels.value_counts().sort_index()))}")

    step("3. Train the models and compare them on the validation set")
    trained = {smote: train_models(*training_set) for smote, training_set in training_sets.items()}
    comparison, reports = compare_models(trained, training_sets, X_validation, y_validation)
    print(comparison.to_string())
    save_table(comparison, "validation_comparison")
    save_text(reports, "validation_reports")

    step("4. Choose the final model and evaluate it on the test set")
    final_name, final_smote = select_model(comparison)
    print(f"Models within {TIE} of the best macro F1 count as tied, and the most accurate of those wins.")
    final_model = Pipeline([("preprocessor", preprocessor), ("model", trained[final_smote][final_name])])
    final_predictions = final_model.predict(X_test)
    final_report = describe_predictions(f"{final_name} (SMOTE: {final_smote}), test set", y_test, final_predictions)
    print(final_report)
    save_text(final_report, "final_model")

    step("5. Feature importance")
    importance = importance_table(trained, X_validation, y_validation, feature_names)
    # save the results to csv
    save_table(importance.set_index("Model"), "feature_importance")
    # Examine importance for each model, write to txt for easier readability and not overfilling terminal
    save_text(importance_text(importance), "feature_importance")

    # ===== Step 5.5: Final Model Importance Test =====
    final_importance = importance[(importance["Model"] == final_name) & (importance["SMOTE"] == final_smote)]
    print(f"Most important features for the final model:\n"
          f"{final_importance[['Feature', 'Permutation Importance']].head(10).round(4).to_string(index=False)}\n")

    cv = make_cv()
    top_features = final_importance["Feature"].head(TOP_FEATURES)
    subset = compare_feature_subset(X_train, y_train, feature_names, top_features, cv)
    print(subset.to_string())
    save_table(subset, "feature_subset")

    step("6. Tune and cross-validate")
    print("Grid search:")
    save_table(grid_search(make_grids(), X_rest, y_rest, cv), "grid_search")

    pipelines = {name: make_pipeline(model) for name, model in make_cv_models().items()}
    cv_scores = cv_table(pipelines, X_rest, y_rest, cv)
    print(f"\nCross-validation:\n{cv_scores.to_string()}")
    print(f"\nWithin one standard deviation of the best: {', '.join(tied_with_best(cv_scores))}")
    save_table(cv_scores, "cross_validation")

    cv_predictions = out_of_fold_predictions(pipelines, X_rest, y_rest, cv)
    save_text("\n\n".join(describe_predictions(f"{name} (out-of-fold predictions)", y_rest, cv_predictions[name])
                          for name in cv_scores.index), "cross_validation_reports")

    step(f"7. Check the models on the test set and on other people (NHANES {EXTERNAL_CYCLE})")
    best_cv_names = cv_scores.index.drop("Baseline")[:TOP_MODELS]
    heldout_models = {f"{final_name} (final model)": final_model,
                      **{name: pipelines[name].fit(X_rest, y_rest) for name in ["Baseline", *best_cv_names]}}
    test_scores = heldout_table(heldout_models, X_test, y_test)
    print(f"Test set of {TRAIN_CYCLE}:\n{test_scores.to_string()}\n")
    save_table(test_scores, f"test_set_{TRAIN_CYCLE}")

    df_external = load_nhanes(EXTERNAL_CYCLE)
    summary(df_external, EXTERNAL_CYCLE)
    external_scores = heldout_table(heldout_models, *split_xy(df_external))
    print(f"\n{external_scores.to_string()}")
    save_table(external_scores, f"external_validation_{EXTERNAL_CYCLE}")

    step("8. Figures")
    family_models = make_family_models()
    plot_epochs(X_train, y_train, X_validation, y_validation)
    plot_learning_curves(family_models, X_rest, y_rest, cv)
    plot_validation_curves(family_models, X_rest, y_rest, cv)
    plot_cv_table(cv_scores)
    plot_cv_confusion(y_rest, {name: cv_predictions[name] for name in family_models})
    plot_test_confusion(final_name, y_test, final_predictions)

    print(f"\nDone in {(time.perf_counter() - start) / 60:.0f} minutes. Everything is saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
