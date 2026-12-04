from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from src.config import SEED


def name_models(models):
    """Gives each model a name, since scikit-learn needs one."""
    return [m if isinstance(m, tuple) else (f"{type(m).__name__}_{i}", m) for i, m in enumerate(models)]


def train(model, X_train, y_train, balanced):
    """Trains a model. balanced=True gives the smaller classes more weight."""
    if balanced:
        return model.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))
    return model.fit(X_train, y_train)


def create_ensemble(models, X_train, y_train, method="soft", balanced=True):
    """
    Combines a list of models into one trained ensemble.
    method can be "soft", "hard" or "stacking".
    """
    named = name_models(models)

    if method in ("soft", "hard"):
        ensemble = VotingClassifier(named, voting=method)
    elif method == "stacking":
        ensemble = StackingClassifier(named, final_estimator=LogisticRegression(max_iter=1000), cv=5)
    else:
        raise ValueError(f"Unknown method '{method}': use 'soft', 'hard' or 'stacking'.")
    return train(ensemble, X_train, y_train, balanced)


def wrap_models(models, wrap, X_train, y_train, balanced):
    """Used by create_bagging and create_boosting. Works with one model or a list."""
    models = models if isinstance(models, list) else [models]
    wrapped = [(name, wrap(model)) for name, model in name_models(models)]

    if len(wrapped) == 1:
        return train(wrapped[0][1], X_train, y_train, balanced)
    return create_ensemble(wrapped, X_train, y_train, method="soft", balanced=balanced)


def create_bagging(models, X_train, y_train, n_estimators=10, balanced=True, seed=SEED):
    """Trains copies of a model on random samples of the data and combines them."""
    return wrap_models(models, lambda m: BaggingClassifier(m, n_estimators=n_estimators, random_state=seed),
                       X_train, y_train, balanced)


def create_boosting(models, X_train, y_train, n_estimators=100, learning_rate=0.5, balanced=True, seed=SEED):
    """
    Trains copies of a model one after another, each focusing on the last one's mistakes.
    Doesn't work with KNN.
    """
    return wrap_models(models, lambda m: AdaBoostClassifier(m, n_estimators=n_estimators,
                                                            learning_rate=learning_rate, random_state=seed),
                       X_train, y_train, balanced)
