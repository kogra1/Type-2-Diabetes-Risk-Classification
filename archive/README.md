# Archive

Earlier versions of the project, kept for reference. The current code is `main.py` and `src/`, and nothing there
depends on this folder.

| Folder | What it is | Replaced by |
|---|---|---|
| `notebooks/` | First exploration, on the older NHANES 2013–2014 data: building the dataset, choosing features and a first decision tree | `src/load_data.py` |
| `tuning_no_cv/` | Settings tried by hand, scored on one validation set | the grid search in `src/cross_validation.py` |
| `cross_validation/` | The same models scored with 5-fold cross-validation, with plots | `src/cross_validation.py` and `src/plots.py` |

The `Output_*.txt` files and the `Plots/` folder are the results saved at the time, when the data had 20 features. It now
has 55, so running the scripts again gives different scores.

To run one of the scripts, use for example `python archive/tuning_no_cv/main_tuning_NOcrossValid.py` from the project
folder. Some of them open a chart and wait until you close it.
