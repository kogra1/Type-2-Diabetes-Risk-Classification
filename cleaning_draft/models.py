"""
Preprocessing, models and search grids shared by run_cv.py and plots.py.

    from models import make_pipeline, make_models, make_grids, make_cv
"""
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from load_data import NUMERIC_COLS, BINARY_COLS

SEED = 35
CLASS_NAMES = ["Low", "Prediabetes", "Diabetes"]
N_SPLITS = 5


def make_preprocessor():
    """
    Imputation (median for numeric, most frequent for 0/1 features) and standardization of the numeric features.
    Returns an unfitted ColumnTransformer.
    """
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC_COLS),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_COLS),
    ])


def make_pipeline(model):
    """
    Preprocessing + a copy of the model, so that the imputer and the scaler are fitted on the training part only.
    """
    return Pipeline([("preprocessor", make_preprocessor()), ("model", clone(model))])


def make_cv():
    """
    The stratified K-fold used everywhere (same folds for every model).
    """
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def make_models():
    """
    Every configuration compared in the report, unfitted.
    The first block is the initial choice for each family.
    The second block is what the grid search actually changed
    (see grid_results.csv). The SVM search confirmed C=10, gamma=0.003.
    """
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(C=1, max_iter=2000, class_weight="balanced", random_state=SEED),
        "KNN (k=25)": KNeighborsClassifier(n_neighbors=25),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=40, class_weight="balanced",
                                                random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced_subsample", random_state=SEED),
        "SVM (rbf)": SVC(kernel="rbf", C=10, gamma=0.003, class_weight="balanced", random_state=SEED),
        "FFNN": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=0.1, early_stopping=True,
                              max_iter=1000, random_state=SEED),
        "Logistic Regression (C=0.01)": LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced",
                                                           random_state=SEED),
        "Random Forest (depth=10, leaf=10)": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=10,
            class_weight="balanced_subsample", random_state=SEED),
        "FFNN (alpha=1)": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1.0,
                                        early_stopping=True, max_iter=1000, random_state=SEED),
    }


def make_grids():
    """
    One search grid per family, with the variants that were tried by hand before.
    Returns {family: (model, grid)}; the grid keys are written for a pipeline ("model__<parameter>").
    """
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
                                {"model__C": [0.01, 0.1, 1, 10]}),
        "KNN": (KNeighborsClassifier(),
                {"model__n_neighbors": [15, 25, 40], "model__weights": ["uniform", "distance"]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                          {"model__max_depth": [5, 7, 10], "model__min_samples_leaf": [20, 40]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                 random_state=SEED),
                          {"model__max_depth": [None, 10], "model__min_samples_leaf": [5, 10]}),
        "SVM (rbf)": (SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
                      {"model__C": [1, 3, 10], "model__gamma": [0.003, 0.01]}),
        "FFNN": (MLPClassifier(activation="relu", early_stopping=True, max_iter=1000, random_state=SEED),
                 {"model__hidden_layer_sizes": [(32,), (64, 32)], "model__alpha": [0.1, 1.0]}),
    }

def make_ensembles():
    """
    Soft voting and stacking of the three configurations that stayed
    within one standard deviation of the best tuned model.
    probability=True is required so the SVM can vote with probabilities.
    """
    voters = [
        ("lr", LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced", random_state=SEED)),
        ("svm", SVC(kernel="rbf", C=10, gamma=0.003, class_weight="balanced",
                    probability=True, random_state=SEED)),
        ("ffnn", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1.0,
                               early_stopping=True, max_iter=1000, random_state=SEED)),
    ]
    return {
        "Soft voting (LR, SVM, FFNN)": VotingClassifier(voters, voting="soft"),
        "Stacking (LR, SVM, FFNN)": StackingClassifier(
            voters,
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            cv=5,
        ),
    }
