"""
Cross-validation on one NHANES cycle, then the best models are tested on a held-out part of the same cycle
and, optionally, on other cycles (external validation: nothing is re-tuned on them).

    python run_cv.py                                  # 2021-2023: cross-validation + test set
    python run_cv.py --test 2017-2020                 # + external validation on 2017-2020
    python run_cv.py --tune --test 2017-2020          # search the grids of models.py instead of the fixed configurations
    python run_cv.py --train 2017-2020 --test 2021-2023
"""
import argparse

import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split

from evaluate import cv_table, evaluate_model, heldout_table, oof_report
from load_data import CYCLES, DEFAULT_CYCLE, TARGET, load_nhanes
from models import SEED, make_cv, make_ensembles, make_grids, make_models, make_pipeline

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)


def split_xy(df):
    return df.drop(columns=TARGET), df[TARGET]


def class_shares(y):
    return (y.value_counts(normalize=True).sort_index() * 100).round(1).tolist()


def tune(X, y, cv):
    """
    Grid search (macro F1, cross-validation) for every family of make_grids().
    Saves all the configurations tried in grid_results.csv.
    Returns {name: pipeline with the best parameters}.
    """
    pipelines, results = {}, []
    for family, (model, grid) in make_grids().items():
        search = GridSearchCV(make_pipeline(model), grid, scoring="f1_macro", cv=cv, n_jobs=-1,
                              return_train_score=True)
        search.fit(X, y)
        print(f"  {family}: best {search.best_params_} (macro F1 {search.best_score_:.4f})", flush=True)
        pipelines[f"{family} (tuned)"] = search.best_estimator_
        found = pd.DataFrame(search.cv_results_)
        results.append(pd.DataFrame({"Family": family, "Parameters": found["params"].astype(str),
                                     "Train F1": found["mean_train_score"], "Validation F1": found["mean_test_score"],
                                     "F1 std": found["std_test_score"]}))
    pd.concat(results).round(4).to_csv("grid_results.csv", index=False)
    return pipelines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default=DEFAULT_CYCLE, choices=list(CYCLES), help="cycle used for training")
    parser.add_argument("--test", nargs="*", default=[], choices=list(CYCLES), help="cycles for external validation")
    parser.add_argument("--tune", action="store_true", help="search the grids instead of using fixed configurations")
    parser.add_argument("--top", type=int, default=6, help="how many of the best models are tested (default 6)")
    parser.add_argument("--work-transport", action="store_true",
                        help="also count work and transport activity (2017-2018 and 2017-2020 only)")
    parser.add_argument("--lenient", action="store_true", help="only warn if a variable is missing in a cycle")
    args = parser.parse_args()
    load = dict(strict=not args.lenient, work_transport=args.work_transport)

    # Data and split (same split as before: same seed, so the test set does not change)
    df = load_nhanes(args.train, **load)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    print(f"Training cycle {args.train}: X_train {X_train.shape}, X_test {X_test.shape}, "
          f"classes (%) {class_shares(y)}")

    # Cross-validation on the training set
    cv = make_cv()
    if args.tune:
        print("\nGrid search:")
        pipelines = {"Baseline": make_pipeline(make_models()["Baseline"]), **tune(X_train, y_train, cv)}
    else:
        pipelines = {name: make_pipeline(model) for name, model in make_models().items()}
        pipelines.update({name: make_pipeline(model) for name, model in make_ensembles().items()})

    print("\nCross-validation:")
    table = cv_table(pipelines, X_train, y_train, cv)
    table.to_csv("cv_report.csv")
    print(table.to_string())
    if args.tune:
        print("(the scores of the tuned models are slightly optimistic: the parameters were chosen on the same folds)")

    # Models whose macro F1 is within one standard deviation of the best cannot be told apart reliably
    ranked = table.drop(index="Baseline")
    best = ranked.index[0]
    tied = ranked.index[ranked["F1-Score"] >= ranked["F1-Score"].iloc[0] - ranked["F1 std"].iloc[0]].tolist()
    print(f"\nBest in cross-validation: {best}\nWithin one std of the best: {tied}")

    top = ranked.index[:args.top].tolist()
    for name in top:
        print(f"\n{name}")
        oof_report(pipelines[name], X_train, y_train, cv)

    # Test set of the training cycle, then the other cycles: the models are trained on the whole training set
    fitted = {name: pipelines[name].fit(X_train, y_train) for name in ["Baseline"] + top}
    print(f"\nTest set of {args.train} (20% of the cycle, never used for training or selection):")
    print(heldout_table(fitted, X_test, y_test).to_string())
    accuracy, confusion, report = evaluate_model(fitted[best], X_test, y_test)
    print(f"\n{best}: test accuracy {accuracy:.4f}\nConfusion matrix:\n{confusion}\n{report}")

    for cycle in args.test:
        if cycle == args.train:
            continue
        df_external = load_nhanes(cycle, **load)
        shared = df_external.index.intersection(df.index)
        if len(shared):
            raise ValueError(f"{len(shared)} participants of {cycle} are also in {args.train}: "
                             f"the two cycles overlap, so this is not an external validation.")
        X_external, y_external = split_xy(df_external)
        print(f"\nExternal validation on {cycle}: {len(df_external)} rows, classes (%) {class_shares(y_external)}")
        table_external = heldout_table(fitted, X_external, y_external)
        table_external.to_csv(f"external_report_{cycle}.csv")
        print(table_external.to_string())
        accuracy, confusion, report = evaluate_model(fitted[best], X_external, y_external)
        print(f"\n{best}: accuracy {accuracy:.4f}\nConfusion matrix:\n{confusion}\n{report}")


if __name__ == "__main__":
    main()
