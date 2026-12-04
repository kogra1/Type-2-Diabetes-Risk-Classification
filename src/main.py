import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score
from load_data import load_nhanes, TARGET, NUMERIC_COLS, BINARY_COLS
from sklearn.inspection import permutation_importance
import numpy as np
from ensemble import create_ensemble, create_bagging, create_boosting
#from xgboost import XGBClassifier
from sklearn.base import clone 
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


SEED = 35
CLASS_NAMES = ["Low", "Prediabetes", "Diabetes"]
#CLASS_NAMES = ["Low", "Diabetes"] # use this if you want to combine prediabetes and diabetes
def logistic_regression(X_train, y_train):
    """
    Trains a logistic regression model.
    Returns the trained model.
    """

    model = LogisticRegression(random_state=SEED)
    model.fit(X_train, y_train)
    return model

def knn_classifier(X_train, y_train, n_neighbors):
    """
    Trains a K-Nearest Neighbors (KNN) classifier.
    Returns the trained model.
    """

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    return model

def decision_tree_classifier(X_train, y_train, depth=None):
    """
    Trains a Decision Tree classifier
    Returns the trained model
    """
    model = DecisionTreeClassifier( max_depth=depth, random_state=SEED)
    model.fit(X_train, y_train)
    return model

def random_forest_classifier(X_train, y_train, n_estimators, depth):
    """
    Trains a Random Forest classifier
    Returns the trained model 
    """
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=depth, random_state=SEED)
    model.fit(X_train, y_train)
    return model

def svm_classifier(X_train, y_train, kernel, C):
    """
    Trains a Support Vector Machine (SVM) classifier.
    Returns the trained model.
    """
    model = SVC(kernel=kernel, C=C, random_state=SEED)
    model.fit(X_train, y_train)
    return model

def feed_forward_neural_network(X_train, y_train, hidden_layer_sizes, activation, max_iter):
    """
    Trains a Feed Forward Neural Network (FFNN).
    Returns the trained model.
    """
    model = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, activation=activation, max_iter=max_iter, random_state=SEED)
    model.fit(X_train, y_train)
    return model

def base_models():
    """
    Returns the untrained base models to combine, as ("name", model) pairs.
    """
    return[
        ("rf", RandomForestClassifier(n_estimators=300, min_samples_split=5, min_samples_leaf=2, random_state=SEED)),
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
        #("xgb", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED))
    ]

def regularized_network():
    """
    Returns an untrained feed-forward neural network with L2 regularization and early stopping.
    """
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True,
                         max_iter=1000, random_state=SEED)

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the trained model on the test set.
    Returns the accuracy, confusion matrix, and classification report.
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0)
    return accuracy, confusion, report

def main():

    # ===== Step 1: Preparing Features and Target =====
    # Loads the cleaned NHANES 2021-2023 data (downloads the raw files on the first run)
    df = load_nhanes()

    # Separates features and target variable (risk: 0 = low, 1 = prediabetes, 2 = diabetes)
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    # ===== Step 2: Dataset Check =====
    # Prints initial data information for inspection
    print(df.head())
    print(df.info())
    print(df.describe())
    print(df.shape)
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Visualizes the distribution of the target variable
    # Currently commented out since i've seen it enough times
    """counts = y.value_counts().sort_index()
    plt.bar(["Low (0)", "Prediabetes (1)", "Diabetes (2)"], counts.values)
    plt.xlabel("Diabetes Risk")
    plt.ylabel("Count")
    plt.title("Distribution of Diabetes Risk")
    plt.show()"""

    # ===== Step 3: Train-Test Split =====
    # Splits the data into 80% train and 20% test using stratified splitting

    
    # Uncomment this if you want to test as a binary classifier between low and diabetes (all prediabetes results are treated as diabetes)
    # y = y.replace({0: 0, 1: 1, 2: 1})
    
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # ===== Step 4: Train-Validation Split =====
    # Splits the training data into 80% train and 20% validation using stratified splitting
    X_train, X_validation, y_train, y_validation = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)
    """
    Stratified splitting ensures that the class distribution is preserved in each split.
    This helps in maintaining the proportion of each class in the training, validation, and test sets.
    Espeically important in this use case due to the unbalanced nature of the risk classes. (58% low, 25% prediabetes, 17% diabetes)
    """

    print(f"X_train.shape: {X_train.shape}, X_validation shape: {X_validation.shape}, X_test.shape: {X_test.shape}, y_test shape: {y_test.shape}, y_train.shape: {y_train.shape}, y_validation.shape: {y_validation.shape}")

    # ===== Step 5: Imputation and Feature Scaling =====
    # Fills missing values (median for numeric, most frequent for 0/1 features),
    # then standardizes the numeric features to have zero mean and unit variance.
    # Fitted on the training set only, so the validation and test sets do not leak into it.
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC_COLS),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_COLS),
    ])
    X_train = preprocessor.fit_transform(X_train)
    X_validation = preprocessor.transform(X_validation)
    X_test = preprocessor.transform(X_test)

    X_train_unsmoted = X_train.copy()
    y_train_unsmoted = y_train.copy()

    # ===== Step 5.5: SMOTE =====

    print("\nClass distribution pre-SMOTE:")
    print(y_train.value_counts().sort_index())

    # Use if you want to use regular SMOTE
    smote = SMOTE(
        sampling_strategy="not majority",
        random_state=SEED,
        k_neighbors=5
    )

    # Use if you want to use BorderlineSMOTE
    """smote = BorderlineSMOTE(
        sampling_strategy="not majority",
        kind='borderline-1',
        random_state=SEED,
        k_neighbors=5
    )"""

    X_train, y_train = smote.fit_resample(X_train, y_train)

    print("\nClass distribution post-SMOTE:")
    print(y_train.value_counts().sort_index())

    # ===== Step 6: Train Multiple Models =====
    # Now also includes permutation importance
    # Define the list of models to be trained and evaluated
    models = [
        ("Logistic Regression", logistic_regression(X_train, y_train)),
        ("KNN (k=3)", knn_classifier(X_train, y_train, 3)),
        ("KNN (k=5)", knn_classifier(X_train, y_train, 5)),
        ("KNN (k=7)", knn_classifier(X_train, y_train, 7)),
        ("KNN (k=9)", knn_classifier(X_train, y_train, 9)),
        ("Decision Tree (depth=None)", decision_tree_classifier(X_train, y_train, depth=None)),
        ("Decision Tree (depth=3)", decision_tree_classifier(X_train, y_train, depth=3)),
        ("Decision Tree (depth=5)", decision_tree_classifier(X_train, y_train, depth=5)),
        ("Decision Tree (depth=7)", decision_tree_classifier(X_train, y_train, depth=7)),
        ("Random Forest (n=50, depth=None)", random_forest_classifier(X_train, y_train, n_estimators=50, depth=None)),
        ("Random Forest (n=50, depth=5)", random_forest_classifier(X_train, y_train, n_estimators=50, depth=5)),
        ("Random Forest (n=50, depth=10)", random_forest_classifier(X_train, y_train, n_estimators=50, depth=10)),
        ("Random Forest (n=100, depth=None)", random_forest_classifier(X_train, y_train, n_estimators=100, depth=None)),
        ("Random Forest (n=100, depth=5)", random_forest_classifier(X_train, y_train, n_estimators=100, depth=5)),
        ("Random Forest (n=100, depth=10)", random_forest_classifier(X_train, y_train, n_estimators=100, depth=10)),
        ("SVM (linear, C=0.1)", svm_classifier(X_train, y_train, kernel="linear", C=0.1)),
        ("SVM (linear, C=1)", svm_classifier(X_train, y_train, kernel="linear", C=1)),
        ("SVM (linear, C=10)", svm_classifier(X_train, y_train, kernel="linear", C=10)),
        ("SVM (rbf, C=0.1)", svm_classifier(X_train, y_train, kernel="rbf", C=0.1)),
        ("SVM (rbf, C=1)", svm_classifier(X_train, y_train, kernel="rbf", C=1)),
        ("SVM (rbf, C=10)", svm_classifier(X_train, y_train, kernel="rbf", C=10)),
        #ensemble models
        ("Soft voting ensemble", create_ensemble(base_models(), X_train, y_train)),
        ("Soft voting ensemble network", create_ensemble(base_models() + [("ensemble network", regularized_network())], X_train, y_train)),
        ("Hard voting ensemble", create_ensemble(base_models(), X_train, y_train, method="hard")),
        ("Stacking ensemble", create_ensemble(base_models(), X_train, y_train, method="stacking")),
        ("ensemble network", create_bagging(regularized_network(), X_train, y_train, seed=SEED)),
        ("Boosted trees (depth=3)", create_boosting(DecisionTreeClassifier(max_depth=3, random_state=SEED), X_train, y_train, seed=SEED)),
        # FFNN: 1 hidden layer with 100 neurons, ReLU activation
        ("FFNN (100, relu)", feed_forward_neural_network(X_train, y_train, hidden_layer_sizes=(100,), activation="relu", max_iter=1000)),
    ]

    models_unsmoted = [
        ("Logistic Regression", logistic_regression(X_train_unsmoted, y_train_unsmoted)),
        ("KNN (k=3)", knn_classifier(X_train_unsmoted, y_train_unsmoted, 3)),
        ("KNN (k=5)", knn_classifier(X_train_unsmoted, y_train_unsmoted, 5)),
        ("KNN (k=7)", knn_classifier(X_train_unsmoted, y_train_unsmoted, 7)),
        ("KNN (k=9)", knn_classifier(X_train_unsmoted, y_train_unsmoted, 9)),
        ("Decision Tree (depth=None)", decision_tree_classifier(X_train_unsmoted, y_train_unsmoted, depth=None)),
        ("Decision Tree (depth=3)", decision_tree_classifier(X_train_unsmoted, y_train_unsmoted, depth=3)),
        ("Decision Tree (depth=5)", decision_tree_classifier(X_train_unsmoted, y_train_unsmoted, depth=5)),
        ("Decision Tree (depth=7)", decision_tree_classifier(X_train_unsmoted, y_train_unsmoted, depth=7)),
        ("Random Forest (n=50, depth=None)", random_forest_classifier(X_train_unsmoted, y_train_unsmoted, n_estimators=50, depth=None)),
        ("Random Forest (n=50, depth=5)", random_forest_classifier(X_train_unsmoted, y_train_unsmoted, n_estimators=50, depth=5)),
        ("Random Forest (n=50, depth=10)", random_forest_classifier(X_train_unsmoted, y_train_unsmoted, n_estimators=50, depth=10)),
        ("Random Forest (n=100, depth=None)", random_forest_classifier(X_train_unsmoted, y_train_unsmoted, n_estimators=100, depth=None)),
        ("Random Forest (n=100, depth=5)", random_forest_classifier(X_train_unsmoted, y_train_unsmoted, n_estimators=100, depth=5)),
        ("Random Forest (n=100, depth=10)", random_forest_classifier(X_train_unsmoted, y_train_unsmoted, n_estimators=100, depth=10)),
        ("SVM (linear, C=0.1)", svm_classifier(X_train_unsmoted, y_train_unsmoted, kernel="linear", C=0.1)),
        ("SVM (linear, C=1)", svm_classifier(X_train_unsmoted, y_train_unsmoted, kernel="linear", C=1)),
        ("SVM (linear, C=10)", svm_classifier(X_train_unsmoted, y_train_unsmoted, kernel="linear", C=10)),
        ("SVM (rbf, C=0.1)", svm_classifier(X_train_unsmoted, y_train_unsmoted, kernel="rbf", C=0.1)),
        ("SVM (rbf, C=1)", svm_classifier(X_train_unsmoted, y_train_unsmoted, kernel="rbf", C=1)),
        ("SVM (rbf, C=10)", svm_classifier(X_train_unsmoted, y_train_unsmoted, kernel="rbf", C=10)),
        #ensemble models
        ("Soft voting ensemble", create_ensemble(base_models(), X_train_unsmoted, y_train_unsmoted)),
        ("Soft voting ensemble network", create_ensemble(base_models() + [("ensemble network", regularized_network())], X_train_unsmoted, y_train_unsmoted)),
        ("Hard voting ensemble", create_ensemble(base_models(), X_train_unsmoted, y_train_unsmoted, method="hard")),
        ("Stacking ensemble", create_ensemble(base_models(), X_train_unsmoted, y_train_unsmoted, method="stacking")),
        ("ensemble network", create_bagging(regularized_network(), X_train_unsmoted, y_train_unsmoted, seed=SEED)),
        ("Boosted trees (depth=3)", create_boosting(DecisionTreeClassifier(max_depth=3, random_state=SEED), X_train_unsmoted, y_train_unsmoted, seed=SEED)),
        # FFNN: 1 hidden layer with 100 neurons, ReLU activation
        ("FFNN (100, relu)", feed_forward_neural_network(X_train_unsmoted, y_train_unsmoted, hidden_layer_sizes=(100,), activation="relu", max_iter=1000)),
    ]

    # Initialize a list to store the evaluation results for each model
    rows = []

    importance_results = []
    feature_names = preprocessor.get_feature_names_out()



    # Iterate over each model, train it, and evaluate its performance on the validation set
    for is_smote, model_set, X_train_set, y_train_set in [
        ("No Smote", models_unsmoted, X_train_unsmoted, y_train_unsmoted),
        ("Smote", models, X_train, y_train)
    ]:
        for name, model in model_set:
            train_accuracy = accuracy_score(y_train_set, model.predict(X_train_set))
            accuracy, confusion, report = evaluate_model(model, X_validation, y_validation)
            y_pred = model.predict(X_validation)

            print(f"{name} Validation Accuracy: {accuracy}")
            print(f"Confusion Matrix:\n{confusion}")
            print(f"Classification Report:\n{report}")

            # Precision, recall, and F1 are macro averages (each of the 3 classes weighted equally)
            rows.append({
                "Model": name,
                "SMOTE": is_smote,
                "Train Accuracy": train_accuracy,
                "Validation Accuracy": accuracy,
                "Precision": precision_score(y_validation, y_pred, average="macro", zero_division=0),
                "Recall": recall_score(y_validation, y_pred, average="macro"),
                "F1-Score": f1_score(y_validation, y_pred, average="macro"),
            })
            # permutation importance handled here 
            result = permutation_importance(
                model,
                X_validation,
                y_validation,
                scoring="f1_macro",
                n_repeats=10,
                random_state=SEED,
                n_jobs=-1
            )

            

            for index, feature in enumerate(feature_names):
                importance_results.append({
                    "Model": name,
                    "SMOTE": is_smote,
                    "Feature": feature,
                    "Permutation Importance": result.importances_mean[index],
                    "Std PermImport": result.importances_std[index],
                })

    # Comparison table of all models on the validation set
    final_report = pd.DataFrame(rows).set_index(["Model", "SMOTE"]).round(4)
    print(final_report.to_string())

    
        
    importances = pd.DataFrame(importance_results)
    # Sort by model name, and by importance within each model
    importances = importances.sort_values(
        ["Model", "SMOTE", "Permutation Importance"],
        ascending=[True, True, False]
    ).reset_index(drop=True)


    # save the results to csv
    importances.to_csv(
        "feature_importance_results.csv",
        index=False
    )
    # Examine importance for each model, write to txt for easier readability and not overfilling terminal
    with open("importance_output.txt", "w") as output_file:
        for (name, smote_status), group in importances.groupby(["Model", "SMOTE"]):
            print(f"\nFeature importance: {name} ({smote_status})", file=output_file)

            """model_importance = (
                importances[importances["Model"] == name]
                .sort_values("Permutation Importance", ascending=False)
            )"""
            model_importance = group.sort_values(
                "Permutation Importance",
                ascending=False
            )

            print(model_importance.to_string(index=False), file=output_file)


    # ===== Step 7: Final Model Selection =====
    # Picks the model with the best validation F1-score (macro).
    # Models within 0.005 of the best count as tied, and the tie goes to the higher validation accuracy.
    tied = final_report[final_report["F1-Score"] >= final_report["F1-Score"].max() - 0.005]
    best_thing = tied["Validation Accuracy"].idxmax()
    best_name = best_thing[0]
    best_smote = best_thing[1]
    if best_smote == "Smote":
        best_model = dict(models)[best_name]
    else:
        best_model = dict(models_unsmoted)[best_name]
    print(f"Best model on the validation set: {best_name}")
    """
    Macro F1 is used instead of accuracy because the classes are unbalanced (58% low risk):
    a model that mostly predicts "low" can get a good accuracy while missing most of the
    prediabetes and diabetes cases. Macro F1 weights the three classes equally.
    A gap under 0.005 is too small to mean much on 917 validation rows, so accuracy settles it.
    """

    # ===== Step 8: Final Test Evaluation =====
    # Evaluate the best model on the test set
    accuracy, confusion, report = evaluate_model(best_model, X_test, y_test)
    print(f"{best_name} Test Accuracy: {accuracy}")
    print(f"Confusion Matrix:\n{confusion}")
    print(f"Classification Report:\n{report}")

    # ===== Step 8.5: Final Model Importance Test =====

    new_importance_results = []
    result = permutation_importance(
            best_model,
            X_validation,
            y_validation,
            scoring="f1_macro",
            n_repeats=10,
            random_state=SEED,
            n_jobs=-1
        )



    for index, feature in enumerate(feature_names):
        new_importance_results.append({
            "Model": best_name,
            "Feature": feature,
            "Permutation Importance": result.importances_mean[index],
            "Std PermImport": result.importances_std[index],
        })

    best_importances = pd.DataFrame(new_importance_results)

    
    for name in best_importances["Model"].unique():
        print(f"\nFeature importance: {name}")

        model_importance = (
            best_importances[best_importances["Model"] == name]
            .sort_values("Permutation Importance", ascending=False)
        )

        print(model_importance.to_string(index=False))
    
    # change number based on how many of the important features you want to use.
    best_features = (
        best_importances.nlargest(25, "Permutation Importance")["Feature"].tolist()
    )
    feature_indices = [index for index, feature in enumerate(feature_names) if feature in best_features]

    # replace with the (untrained) model you want to test
    drop_name = "SVM (linear, C=0.1)"
    drop_model = SVC(kernel="linear", C=0.1, random_state=SEED)

    # The top features were picked using the validation set, so scoring the reduced model there would flatter it.
    # Instead, all features vs the top ones are compared with 5-fold cross-validation on the training rows.
    # The test set stays reserved for the final model in Step 8.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print()
    
    for label, columns in [
        (f"all {len(feature_names)} features", slice(None)),
        (f"top {len(feature_indices)} features", feature_indices)
    ]:
        scores = cross_validate(
            drop_model,
            X_train_unsmoted[:, columns],
            y_train_unsmoted,
            cv=cv,
            scoring=["accuracy", "f1_macro"]
        )
        
        print(
            f"{drop_name}, {label}: "
            f"CV accuracy {scores['test_accuracy'].mean():.4f}, "
            f"CV macro F1 {scores['test_f1_macro'].mean():.4f}")


    cv_model = ImbPipeline([
        ("smote", SMOTE(random_state=SEED, k_neighbors=5)),
        ("classifier", clone(drop_model))
    ])
    for label, columns in [
        (f"all {len(feature_names)} features", slice(None)),
        (f"top {len(feature_indices)} features", feature_indices)
    ]:
        scores = cross_validate(
            cv_model,
            X_train_unsmoted[:, columns],
            y_train_unsmoted,
            cv=cv,
            scoring=["accuracy", "f1_macro"]
        )

        print(
            f"{drop_name}, {label}: "
            f"CV accuracy {scores['test_accuracy'].mean():.4f}, "
            f"CV macro F1 {scores['test_f1_macro'].mean():.4f}"
        )


if __name__ == "__main__":
    main()
