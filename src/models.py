from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.ensemble import create_bagging, create_boosting, create_ensemble


# Models compared on the validation set

def make_single_models():
    """Returns the untrained single models."""
    models = {"Logistic Regression": LogisticRegression(random_state=SEED)}
    for k in (3, 5, 7, 9):
        models[f"KNN (k={k})"] = KNeighborsClassifier(n_neighbors=k)
    for depth in (None, 3, 5, 7):
        models[f"Decision Tree (depth={depth})"] = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
    for n in (50, 100):
        for depth in (None, 5, 10):
            models[f"Random Forest (n={n}, depth={depth})"] = RandomForestClassifier(
                n_estimators=n, max_depth=depth, random_state=SEED)
    for kernel in ("linear", "rbf"):
        for C in (0.1, 1, 10):
            models[f"SVM ({kernel}, C={C})"] = SVC(kernel=kernel, C=C, random_state=SEED)
    # FFNN: 1 hidden layer with 100 neurons, ReLU activation
    models["FFNN (100, relu)"] = MLPClassifier(hidden_layer_sizes=(100,), activation="relu", max_iter=1000,
                                               random_state=SEED)
    return models


def make_voters():
    """Returns the models that the ensembles combine."""
    return [
        ("rf", RandomForestClassifier(n_estimators=300, min_samples_split=5, min_samples_leaf=2, random_state=SEED)),
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
    ]


def make_regularized_network():
    """Returns an untrained neural network with regularization and early stopping."""
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True, max_iter=1000, random_state=SEED)


def train_models(X_train, y_train):
    """Trains all the single models and ensembles."""
    trained = {name: model.fit(X_train, y_train) for name, model in make_single_models().items()}

    #ensemble models
    network = ("ensemble network", make_regularized_network())
    trained["Soft voting ensemble"] = create_ensemble(make_voters(), X_train, y_train)
    trained["Soft voting ensemble network"] = create_ensemble(make_voters() + [network], X_train, y_train)
    trained["Hard voting ensemble"] = create_ensemble(make_voters(), X_train, y_train, method="hard")
    trained["Stacking ensemble"] = create_ensemble(make_voters(), X_train, y_train, method="stacking")
    trained["Bagged networks"] = create_bagging(make_regularized_network(), X_train, y_train)
    trained["Boosted trees (depth=3)"] = create_boosting(DecisionTreeClassifier(max_depth=3, random_state=SEED),
                                                         X_train, y_train)
    return trained


# Models compared by cross-validation

def make_family_models():
    """
    Every configuration compared in the report, unfitted.
    The first block is the initial choice for each family.
    The second block is what the grid search actually changed
    (see results/grid_search.csv). The SVM search confirmed C=10, gamma=0.003.
    """
    return {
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


def make_family_ensembles():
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


def make_cv_models():
    """All the models compared with cross-validation."""
    return {"Baseline": DummyClassifier(strategy="most_frequent"), **make_family_models(), **make_family_ensembles()}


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
