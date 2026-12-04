from pathlib import Path

SEED = 35
N_SPLITS = 5
CLASS_NAMES = ["Low", "Prediabetes", "Diabetes"]
#CLASS_NAMES = ["Low", "Diabetes"] # use this if you want to combine prediabetes and diabetes

TRAIN_CYCLE = "2021-2023"
EXTERNAL_CYCLE = "2017-2020"   # only for testing on different people

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
