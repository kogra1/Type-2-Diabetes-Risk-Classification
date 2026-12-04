"""
Loads NHANES cycles as model-ready DataFrames: one row per adult, the features plus the risk label.

    from src.load_data import load_nhanes, TARGET
    df = load_nhanes()                    # August 2021 - August 2023 (default)
    df = load_nhanes("2017-2020")         # another cycle
    X, y = df.drop(columns=TARGET), df[TARGET]

External validation (fit on one cycle, test on another):
    train, test = load_nhanes("2021-2023"), load_nhanes("2017-2020")

Several cycles together, with the cycle of every row (e.g. for GroupKFold):
    df, groups = load_cycles(["2021-2023", "2017-2018"])

Supported cycles: see CYCLES. Note that "2017-2020" (pre-pandemic file) already contains
the participants of "2017-2018": do not combine the two. Older cycles (2015-2016 and before) use
other questionnaires for alcohol, sleep, blood pressure and physical activity, so they are not supported.

Missing values stay as NaN: fill them in after the train/test split.
Run `python -m src.load_data [cycle ...]` from the project folder for a quick summary of one or more cycles.
"""
import os
import sys
import urllib.request
import warnings
import numpy as np
import pandas as pd
import pyreadstat

from src.config import DATA_DIR, TRAIN_CYCLE

URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"

# A file is called pattern.format(base=...): "DEMO" -> "DEMO_L", "P_DEMO", ...
CYCLES = {
    "2021-2023": dict(year=2021, pattern="{base}_L"),   # August 2021 - August 2023
    "2017-2020": dict(year=2017, pattern="P_{base}"),   # 2017 - March 2020 (pre-pandemic file)
    "2017-2018": dict(year=2017, pattern="{base}_J"),
}
DEFAULT_CYCLE = TRAIN_CYCLE

FILES = ["DEMO", "GHB", "DIQ", "BMX", "BPXO", "DR1TOT",
         "PAQ", "SMQ", "SLQ", "ALQ", "MCQ",
         "HUQ", "BPQ", "WHQ", "KIQ_U", "DPQ",   # health history
         "HDL", "TCHOL", "HSCRP", "CBC"]        # blood tests

TARGET = "risk"   # 0 = low, 1 = prediabetes, 2 = diabetes
NUMERIC_COLS = ["RIDAGEYR", "INDFMPIR", "BMXBMI", "waist_height_ratio", "sbp_mean", "dbp_mean",
                "DR1TKCAL", "DR1TCARB", "DR1TSUGR", "DR1TFIBE", "DR1TTFAT", "DR1TSFAT",
                "equivalent_min", "PAD680", "SLD012", "smoking_status", "alcohol_per_week",
                # demographics and body
                "DMDEDUC2", "BMXWT", "BMXHT", "BMXHIP", "BMXARMC", "BMXLEG", "pulse_mean", "SLD013",
                # health history
                "HUQ010", "KIQ481", "WHD050", "phq9",
                # blood tests
                "LBDHDD", "LBXTC", "LBXHSCRP", "LBXWBCSI", "LBXHGB", "LBXRDW", "LBXMCVSI", "LBXPLTSI", "LBXNEPCT"]
BINARY_COLS = ["RIAGENDR", "ALQ111", "cardio_history",
               "race_mexican", "race_other_hispanic", "race_white", "race_black", "race_asian", "race_other",
               "DMDBORN4", "BPQ020", "BPQ080", "MCQ160A", "MCQ160L", "MCQ160M", "KIQ022", "WHQ070"]

# Features copied as they are from the source files (same name in every supported cycle)
DIRECT_COLS = ["RIDAGEYR", "INDFMPIR", "BMXBMI", "SLD012",
               "DR1TKCAL", "DR1TCARB", "DR1TSUGR", "DR1TFIBE", "DR1TTFAT", "DR1TSFAT",
               "BMXWT", "BMXHT", "BMXHIP", "BMXARMC", "BMXLEG", "SLD013",
               "LBDHDD", "LBXTC", "LBXHSCRP", "LBXWBCSI", "LBXHGB", "LBXRDW", "LBXMCVSI", "LBXPLTSI", "LBXNEPCT"]


# ----------------------------------------------------------------------------------------------
# Reading and merging the files of a cycle
# ----------------------------------------------------------------------------------------------

def check_cycle(cycle):
    """
    Raises a ValueError if the cycle is not supported.
    """
    if cycle not in CYCLES:
        raise ValueError(f"Unknown cycle '{cycle}': choose one of {list(CYCLES)}.")


def check_overlap(cycles):
    """
    Raises a ValueError if the same people are in more than one of the cycles.
    2017-2018 is part of 2017-2020, but the participants have different IDs there, so the IDs can't show it.
    """
    if len(set(cycles)) < len(cycles) or {"2017-2018", "2017-2020"} <= set(cycles):
        raise ValueError(f"Some participants are in more than one of these cycles: {', '.join(cycles)}.")


def read_file(base, cycle=DEFAULT_CYCLE):
    """
    Downloads an NHANES file the first time (cached in data/nhanes_<cycle>/), then reads it.
    base is the name without the cycle part, e.g. "DEMO". Returns it as a DataFrame.
    """
    check_cycle(cycle)
    spec = CYCLES[cycle]
    name = spec["pattern"].format(base=base)
    folder = os.path.join(DATA_DIR, "nhanes_" + cycle.replace("-", "_"))
    path = os.path.join(folder, name + ".xpt")
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        url = URL.format(year=spec["year"], name=name)
        print(f"  downloading {name}.xpt ({cycle})", flush=True)
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)   # a half-downloaded file never gets the final name
        except Exception as error:
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
            raise RuntimeError(f"Could not download {url}: {error}") from error
    df, _ = pyreadstat.read_xport(path, encoding="windows-1252")
    return df


def merge_files(cycle=DEFAULT_CYCLE):
    """
    Joins every file of the cycle on the participant ID (SEQN), starting from the demographics.
    A column that is already present (e.g. a weight repeated in every lab file) is kept only once.
    Returns the merged DataFrame.
    """
    df = None
    for base in FILES:
        part = read_file(base, cycle)
        if df is None:
            df = part
            continue
        part = part.drop(columns=[c for c in part.columns if c in df.columns and c != "SEQN"])
        df = df.merge(part, on="SEQN", how="left")
    return df


# ----------------------------------------------------------------------------------------------
# Building the features
# ----------------------------------------------------------------------------------------------

class SourceColumns:
    """
    Access to the source columns of a cycle. A column that does not exist gives NaN (instead of a
    crash) and is recorded in .missing, so that load_nhanes can report all the problems at once.
    """

    def __init__(self, df):
        self.df = df
        self.missing = set()

    def has(self, name):
        return name in self.df.columns

    def __call__(self, name):
        if name in self.df.columns:
            return self.df[name]
        self.missing.add(name)
        return pd.Series(np.nan, index=self.df.index)

    def cols(self, names):
        """
        Several columns as a DataFrame.
        """
        return pd.concat([self(n).rename(n) for n in names], axis=1)

    def first(self, *names):
        """
        The first existing column among several names, for variables renamed between cycles.
        """
        for name in names:
            if name in self.df.columns:
                return self.df[name]
        self.missing.add("/".join(names))
        return pd.Series(np.nan, index=self.df.index)


def minutes_per_week(times, unit, minutes):
    """
    Leisure activity: times per day/week/month/year x minutes each time -> minutes per week.
    Returns 0 for people who never do it.
    """
    per_week = times.replace([7777, 9999], np.nan) * unit.map({"D": 7, "W": 1, "M": 12 / 52, "Y": 1 / 52})
    return (per_week * minutes.replace([7777, 9999], np.nan)).mask(times == 0, 0)


def gpaq_minutes(c, flag, days, minutes):
    """
    Questionnaire in the GPAQ format (2017-2018 and 2017-2020): yes/no question, days per week and
    minutes per day -> minutes per week. 0 for people who answer no, NaN if refused / don't know.
    """
    answer = c(flag)
    per_week = c(days).where(c(days) < 77) * c(minutes).where(c(minutes) < 7777)   # 77/7777 = refused
    return per_week.where(answer == 1, 0).where(answer.isin([1, 2]))


def activity_minutes(c, work_transport=False):
    """
    Moderate + 2 x vigorous minutes per week (WHO convention).
    The 2021-2023 questionnaire only asks about leisure-time activity. The 2017-2018 and 2017-2020 ones also
    ask about work and transport: by default these are left out, so the feature means the same in every cycle.
    """
    if c.has("PAD790Q"):   # 2021-2023
        return (minutes_per_week(c("PAD790Q"), c("PAD790U"), c("PAD800"))
                + 2 * minutes_per_week(c("PAD810Q"), c("PAD810U"), c("PAD820")))

    vigorous = gpaq_minutes(c, "PAQ650", "PAQ655", "PAD660")
    moderate = gpaq_minutes(c, "PAQ665", "PAQ670", "PAD675")
    if work_transport:
        vigorous = vigorous + gpaq_minutes(c, "PAQ605", "PAQ610", "PAD615")
        moderate = (moderate + gpaq_minutes(c, "PAQ620", "PAQ625", "PAD630")
                    + gpaq_minutes(c, "PAQ635", "PAQ640", "PAD645"))
    return moderate + 2 * vigorous


def build_features(df, work_transport=False):
    """
    Builds the features and the risk label from the merged and filtered files.
    Codes like 7/9, 777/999, 7777/9999 mean refused / don't know and become NaN.
    Returns the DataFrame and the set of source columns that were not found.
    """
    c = SourceColumns(df)
    X = pd.DataFrame({name: c(name) for name in DIRECT_COLS})

    X["RIAGENDR"] = c("RIAGENDR").map({1: 0, 2: 1})                        # 0 = male, 1 = female
    X["waist_height_ratio"] = c("BMXWAIST") / c("BMXHT")
    X["sbp_mean"] = c.cols(["BPXOSY1", "BPXOSY2", "BPXOSY3"]).mean(axis=1)  # mean of 3 readings
    X["dbp_mean"] = c.cols(["BPXODI1", "BPXODI2", "BPXODI3"]).mean(axis=1)
    X["pulse_mean"] = c.cols(["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]).mean(axis=1)
    X["PAD680"] = c("PAD680").replace([7777, 9999], np.nan)                 # minutes sitting per day
    X["equivalent_min"] = activity_minutes(c, work_transport)

    # 0 = never smoked, 1 = former smoker, 2 = current smoker
    smq020, smq040 = c("SMQ020"), c("SMQ040")
    X["smoking_status"] = np.select([smq020 == 2, smq040.isin([1, 2]), smq040 == 3],
                                    [0, 2, 1], default=np.nan)

    # drinks per week = drinking days per week x drinks per day (0 if never drank or not in the past year)
    alq111 = c("ALQ111")
    X["ALQ111"] = alq111.map({1: 1, 2: 0})                                 # 1 = ever had a drink
    days_per_week = c("ALQ121").map({0: 0, 1: 7, 2: 6, 3: 3.5, 4: 2, 5: 1, 6: 2.5 * 12 / 52,
                                     7: 12 / 52, 8: 9 / 52, 9: 4.5 / 52, 10: 1.5 / 52})
    drinks = days_per_week * c("ALQ130").replace([777, 999], np.nan)
    X["alcohol_per_week"] = drinks.mask(days_per_week == 0, 0).mask(alq111 == 2, 0)

    # 1 = ever told heart failure, coronary disease, angina, heart attack or stroke
    heart = c.cols(["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"])
    X["cardio_history"] = np.select([(heart == 1).any(axis=1), (heart == 2).all(axis=1)],
                                    [1, 0], default=np.nan)

    # Race/ethnicity: one 0/1 column per group
    race = {1: "race_mexican", 2: "race_other_hispanic", 3: "race_white",
            4: "race_black", 6: "race_asian", 7: "race_other"}
    for code, name in race.items():
        X[name] = (c("RIDRETH3") == code).astype(int)

    # Yes/no answers: 1 = yes, 0 = no (DMDBORN4: 1 = born in the US)
    for name in ["DMDBORN4", "BPQ020", "BPQ080", "MCQ160A", "MCQ160L", "MCQ160M", "KIQ022", "WHQ070"]:
        X[name] = c(name).map({1: 1, 2: 0})

    # Ordered answers: education (1-5), general health (1 = excellent, 5 = poor), night urination (0-5)
    # KIQ480 was renamed KIQ481 in 2021-2023 (same question, small change in the wording)
    X["DMDEDUC2"] = c("DMDEDUC2").replace([7, 9], np.nan)
    X["HUQ010"] = c("HUQ010").replace([7, 9], np.nan)
    X["KIQ481"] = c.first("KIQ481", "KIQ480").replace([7, 9], np.nan)
    X["WHD050"] = c("WHD050").replace([7777, 9999], np.nan)                 # weight a year ago (pounds)

    # Depression score (PHQ-9): 9 answers of 0-3 added up, NaN unless all 9 are answered
    phq = c.cols([f"DPQ0{i}0" for i in range(1, 10)]).replace([7, 9], np.nan)
    X["phq9"] = phq.sum(axis=1, min_count=9)

    # Label: HbA1c >= 6.5 or diagnosed -> 2, HbA1c 5.7-6.4 or "borderline" -> 1, else 0
    X = X[NUMERIC_COLS + BINARY_COLS].astype(float)
    hba1c, diagnosis = c("LBXGH"), c("DIQ010")
    X[TARGET] = np.select([(hba1c >= 6.5) | (diagnosis == 1),
                           (hba1c >= 5.7) | (diagnosis == 3)], [2, 1], default=0)

    empty = {name for name in NUMERIC_COLS + BINARY_COLS if X[name].isna().all()}
    return X, c.missing | empty


# ----------------------------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------------------------

def cache_path(cycle, work_transport):
    suffix = "_work_transport" if work_transport else ""
    return os.path.join(DATA_DIR, f"features_{cycle.replace('-', '_')}{suffix}.csv")


def load_nhanes(cycle=DEFAULT_CYCLE, strict=True, use_cache=True, work_transport=False):
    """
    Returns one row per adult (index = SEQN): the features plus the risk label.
    strict: raise an error if a variable is missing in the cycle (False: only a warning, the feature is NaN).
    use_cache: the finished DataFrame is saved in data/features_<cycle>.csv and reused while that file is
               newer than load_data.py (use_cache=False to rebuild it).
    work_transport: also count work and transport activity in equivalent_min (2017-2018 and 2017-2020 only).
    """
    check_cycle(cycle)
    cache = cache_path(cycle, work_transport)
    if use_cache and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(__file__):
        return pd.read_csv(cache, index_col=0, float_precision="round_trip")

    df = merge_files(cycle)

    # Keep adults (20+) who did the exam, have an HbA1c result and are not pregnant
    df = df[(df.RIDAGEYR >= 20) & (df.RIDSTATR == 2) & df.LBXGH.notna() & (df.RIDEXPRG != 1)]
    df = df.set_index(df.SEQN.astype(int))

    X, missing = build_features(df, work_transport)
    if missing:
        message = (f"Cycle {cycle}: these variables are missing or entirely empty: {sorted(missing)}. "
                   f"The features built from them are NaN.")
        if strict:
            raise ValueError(message + " Use strict=False to continue anyway.")
        warnings.warn(message)
    elif use_cache:
        os.makedirs(DATA_DIR, exist_ok=True)
        X.to_csv(cache)
    return X


def load_cycles(cycles, **kwargs):
    """
    Stacks several cycles. Returns the DataFrame and a Series with the cycle of every row.
    """
    check_overlap(cycles)
    parts = {cycle: load_nhanes(cycle, **kwargs) for cycle in cycles}
    df = pd.concat(parts.values())
    groups = pd.Series(np.repeat(list(parts), [len(p) for p in parts.values()]), index=df.index, name="cycle")
    return df, groups


def summary(df, cycle=""):
    """
    Prints the size, the class proportions and the features with a lot of missing values.
    """
    print(f"\n{cycle}: {len(df)} rows, {df.shape[1] - 1} features")
    print((df[TARGET].value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    missing = (df.drop(columns=TARGET).isna().mean() * 100).round(1)
    print("features with more than 20% missing:", missing[missing > 20].to_dict())


if __name__ == "__main__":
    for name in (sys.argv[1:] or [DEFAULT_CYCLE]):
        summary(load_nhanes(name), name)
