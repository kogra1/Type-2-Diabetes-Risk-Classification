# Type 2 Diabetes Risk Classification

# Authors
1. Kyle O'Grady
2. Nicolò Zanotti
3. Lilith Sagarin

Predicts whether an adult is at **low risk**, has **prediabetes** or has **diabetes**, using health survey data from
[NHANES](https://wwwn.cdc.gov/nchs/nhanes/) (the US National Health and Nutrition Examination Survey).

The models use 55 features: demographics, body measurements, blood pressure, diet, physical activity, sleep, smoking,
alcohol, health history and routine blood tests. HbA1c and the diabetes questionnaire define the three groups, so they
are never used as features.

| Group | Definition | Share of adults |
|---|---|---|
| Low | HbA1c below 5.7% and no diagnosis | 57.8% |
| Prediabetes | HbA1c from 5.7% to 6.4%, or told "borderline" by a doctor | 25.3% |
| Diabetes | HbA1c of 6.5% or more, or diagnosed by a doctor | 16.9% |

## Run it

You need Python 3.12 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install -r requirements.txt
python main.py
```

`main.py` runs the whole pipeline, from downloading the data to drawing the figures. It takes about 10 minutes on a
16-core computer. The first run downloads about 80 MB of NHANES files into `data/`; later runs reuse them.

## Results

The final model is a soft voting ensemble: it averages the probabilities of a random forest, a logistic regression and
a neural network.

| | Accuracy | Macro F1 | Macro F1 of always guessing "low" |
|---|---|---|---|
| Test set: 1,146 adults from 2021–2023 | 62.4% | 0.57 | 0.24 |
| Other people: 8,005 adults from 2017–2020 | 61.8% | 0.59 | 0.23 |

On the test set it correctly identifies 70% of the low risk group, 43% of prediabetes and 66% of diabetes. Prediabetes
is the hardest group, because it sits between the other two on one continuous measurement.

Macro F1 weights the three groups equally. Accuracy alone is misleading here: always guessing "low" is 57.8% accurate
on the test set, but finds nobody at risk.

The best models are very close to each other. In 5-fold cross-validation, the top seven configurations score within one
standard deviation of the best score, so the choice between them matters less than the data.

<img src="results/figures/5b_confusion_test.png" alt="Confusion matrix of the final model on the test set" width="420">

## What the pipeline does

1. **Load:** downloads and joins 20 NHANES files, keeps adults aged 20 and over who are not pregnant and have an HbA1c
   result, and builds the features.
2. **Split and preprocess:** 64% training, 16% validation, 20% test. Missing values are filled in and numeric features
   standardized, using the training rows only.
3. **Compare:** trains 28 models twice, with and without SMOTE, and scores them on the validation set.
4. **Choose and test:** picks the best macro F1 on the validation set (if models are within 0.005, the most accurate one
   wins), then scores that model on the test set.
5. **Feature importance:** shuffles one feature at a time and measures how much the macro F1 drops.
6. **Tune and cross-validate:** runs a grid search for each model family, then 5-fold cross-validation.
7. **Check on other people:** scores the final model and the best cross-validated ones on the test set and on
   NHANES 2017–2020.
8. **Figures:** draws the learning curves, validation curves and confusion matrices.

Steps 6 to 8 support the final model but do not change which one is chosen.

## Project structure

```
main.py                    runs the whole pipeline
requirements.txt
src/
    config.py              settings: random seed, NHANES cycles, folders
    load_data.py           downloads NHANES, builds the features and the label
    preprocessing.py       splits, missing values, scaling, SMOTE
    models.py              every model and the grid search settings
    ensemble.py            voting, stacking, bagging and boosting helpers
    selection.py           validation comparison and choice of the final model
    evaluate.py            scores and reports
    importance.py          feature importance
    cross_validation.py    grid search and 5-fold cross-validation
    plots.py               figures
results/                   everything main.py saves (tables, reports, figures)
archive/                   earlier versions, kept for reference
```

The main files in `results/`:

| File | Contents |
|---|---|
| `final_model.txt` | The final model on the test set |
| `validation_comparison.csv` | Every model on the validation set, with and without SMOTE |
| `cross_validation.csv`, `grid_search.csv` | Cross-validation scores and every setting tried |
| `test_set_2021-2023.csv`, `external_validation_2017-2020.csv` | The best models on the test set and on other people |
| `feature_importance.csv` | Importance of every feature for every model |
